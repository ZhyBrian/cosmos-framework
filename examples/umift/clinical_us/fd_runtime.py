# SPDX-License-Identifier: OpenMDW-1.1

"""Cosmos recipe registration, checkpoint verification and short FD probes."""

from __future__ import annotations

import copy
import hashlib
import json
import random
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from examples.umift.clinical_us import fd


def prepare_video(frames: torch.Tensor, *, pad_multiple: int, resize_long_edge: int | None):
    from examples.umift.clinical_us.us0 import Geometry

    geometry = Geometry.make(frames.shape[-2:], pad_multiple, resize_long_edge)
    gray = torch.from_numpy(geometry.pad_uint8(frames.cpu().numpy()))
    return gray.unsqueeze(0).repeat(3, 1, 1, 1), geometry


def restore_video(decoded: torch.Tensor, geometry: Any) -> torch.Tensor:
    return torch.as_tensor(geometry.restore(decoded.unsqueeze(0).cpu().numpy())) / 255.0


def make_tokenizer(tokenizer_config):
    from cosmos_framework.datasets.generator.augmentors.text_tokenizer import TextTokenizerTransform

    return TextTokenizerTransform(
        input_keys=["ai_caption"], output_keys=["text_token_ids"],
        args={"tokenizer_config": tokenizer_config, "cfg_dropout_rate": 0.0},
    )


def make_dataset(manifest_path, fps, domain_id, seed, pad_multiple, resize_long_edge, tokenizer_config):
    source, windows = fd.load_manifest(manifest_path)
    transform = partial(
        fd.training_sample,
        prepare=partial(prepare_video, pad_multiple=pad_multiple, resize_long_edge=resize_long_edge),
        fps=fps, domain_id=domain_id, tokenize=make_tokenizer(tokenizer_config),
    )
    return fd.ClinicalFDWindows(source, windows, transform, seed=seed)


def make_packing_loader(**kwargs):
    from cosmos_framework.datasets.generator.joint_dataloader import (
        PackingDataLoader,
        _split_collated_samples,
        custom_collate_fn,
    )

    if kwargs["max_samples_per_batch"] != 1 or kwargs["max_sequence_length"] is not None:
        raise ValueError("FD resume requires one window per rank per microbatch without packer truncation")

    class FDPackingLoader(PackingDataLoader):
        def fixed_probe_batch(self):
            """Materialize rank-local microbatch zero without consuming the live iterator."""
            rank_loader = self.dataloader_list[0]
            dataset = copy.copy(rank_loader.dataset)
            dataset.set_start_iteration(0)
            sample = next(iter(dataset))
            row, = _split_collated_samples(custom_collate_fn([sample]))
            row["dataset_name"] = rank_loader.dataset_name
            batch = {}
            self._update_output_batch(batch, row)
            return batch

        def set_start_iteration(self, iteration: int) -> None:
            super().set_start_iteration(iteration)
            self.dataloader_list[0].dataset.set_start_iteration(iteration)
            for buffer in self.buffers:
                buffer.clear()
            self.dataloaders = [iter(loader) for loader in self.dataloader_list]

    return FDPackingLoader(**kwargs)


def checkpoint_evidence(model: Any, model_component: str | Path) -> dict[str, Any]:
    """Check exact model keys and global shapes, including every action projection."""
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    expected = get_model_state_dict(model)
    metadata = FileSystemReader(str(model_component)).read_metadata().state_dict_metadata
    missing = sorted(expected.keys() - metadata.keys())
    unexpected = sorted(metadata.keys() - expected.keys())
    mismatched = sorted(
        key for key in expected.keys() & metadata.keys()
        if tuple(expected[key].shape) != tuple(metadata[key].size)
    )
    if missing or unexpected or mismatched:
        raise ValueError(f"FD DCP mismatch: missing={missing}, unexpected={unexpected}, shape={mismatched}")
    action_shapes = {
        key: list(metadata[key].size) for key in sorted(metadata)
        if any(part in key.split(".") for part in ("action2llm", "llm2action", "action_modality_embed"))
    }
    if not action_shapes:
        raise ValueError("FD DCP has no action projection parameters")
    return {"model_keys": len(expected), "action_shapes": action_shapes}


def build_checked_optimizer(model, optimizer_type, keys_to_select, **kwargs):
    from cosmos_framework.trainer.optimization.optimizer_factory import build_optimizer

    if tuple(keys_to_select) != fd.TRAINABLE_MODULES:
        raise ValueError("FD optimizer must use the common H5 trainable module list")
    optimizer = build_optimizer(model, optimizer_type, keys_to_select=keys_to_select, **kwargs)
    selected = {
        id(parameter)
        for inner in optimizer.optimizers
        for group in inner.param_groups
        for parameter in group["params"]
    }
    by_name = dict(model.named_parameters())
    trainable = {name for name, parameter in by_name.items() if parameter.requires_grad}
    if selected != {id(by_name[name]) for name in trainable}:
        raise RuntimeError("FD optimizer parameters and requires_grad flags differ")
    counts = {module: sum(module in name for name in trainable) for module in fd.TRAINABLE_MODULES}
    if not all(counts.values()) or any(not any(module in name for module in counts) for name in trainable):
        raise RuntimeError("FD trainable parameters differ from the reviewed H5 module list")
    if any("tokenizer" in name for name in trainable):
        raise RuntimeError("FD video tokenizer must be frozen")
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        evidence = {"fd_parameter_tensors": counts, "fd_frozen_tensors": len(by_name) - len(trainable)}
        print(json.dumps(evidence), flush=True)
    return optimizer


def register_experiment() -> None:
    from hydra.core.config_store import ConfigStore

    from cosmos_framework.configs.base.experiment.action.posttrain_config.action_fd_umift_edge_history import (
        action_fd_umift_edge_h5,
    )
    from cosmos_framework.utils.lazy_config import LazyCall as L
    from examples.umift.clinical_us.fd_training_checks import FDCheckpointer, FDUpdateCheck

    experiment = copy.deepcopy(action_fd_umift_edge_h5)
    experiment.job.name = fd.EXPERIMENT
    experiment.job.project = "cosmos3_clinical_us"
    experiment.model.config.tokenizer.vae_path = "${oc.env:WAN_VAE_PATH}"
    # The native 608x672 canvas uses tier 480. Both 5 and 21 frames fit 1 + 4k.
    experiment.model.config.tokenizer.encode_chunk_frames["480"] = 4
    experiment.optimizer._target_ = L(build_checked_optimizer)()._target_
    experiment.optimizer.optimizer_type = "adamw"
    experiment.optimizer.keys_to_select = list(fd.TRAINABLE_MODULES)
    experiment.checkpoint.type = L(FDCheckpointer)()
    experiment.trainer.callbacks.fd_update = L(FDUpdateCheck)(
        enabled=False, probe_seed=None, prefix_atol=None, reload_atol=None,
    )
    experiment.dataloader_train._target_ = L(make_packing_loader)()._target_
    experiment.dataloader_train.dataset_name = "clinical_us_fd"
    experiment.dataloader_train.dataloader.generator.seed = "${trainer.seed}"
    experiment.dataloader_train.dataloader.datasets = {
        "clinical_us": {
            "ratio": 1,
            "dataset": L(make_dataset)(
                manifest_path="${oc.env:US_FD_MANIFEST}",
                fps="${oc.decode:${oc.env:US_FD_FPS}}",
                domain_id="${oc.decode:${oc.env:US_FD_DOMAIN_ID}}",
                seed="${trainer.seed}",
                pad_multiple="${oc.decode:${oc.env:US_FD_PAD_MULTIPLE}}",
                resize_long_edge="${oc.decode:${oc.env:US_FD_RESIZE_LONG_EDGE}}",
                tokenizer_config="${model.config.vlm_config.tokenizer}",
            ),
        },
    }
    for key in ("betas", "eps", "lr", "weight_decay"):
        experiment.optimizer[key] = "???"
    for key in experiment.optimizer.lr_multipliers:
        experiment.optimizer.lr_multipliers[key] = "???"
    for key in ("cycle_lengths", "f_max", "f_min", "f_start", "warm_up_steps"):
        experiment.scheduler[key] = "???"
    experiment.trainer.seed = 42
    # FD conditions on every action, so llm2action may have no computed gradient.
    experiment.trainer.eager_init_optimizer_state = True
    for key in ("grad_accum_iter", "logging_iter", "max_iter"):
        experiment.trainer[key] = "???"
    experiment.checkpoint.save_iter = "???"
    experiment.model.config.parallelism.data_parallel_shard_degree = "???"
    experiment.model.config.parallelism.data_parallel_replicate_degree = "???"
    experiment.model.config.precision = "???"
    ConfigStore.instance().store(group="experiment", package="_global_", name=fd.EXPERIMENT, node=experiment)


def load_model(sft_toml: str | Path, checkpoint: str | Path, *, extra_overrides: list[str] | None = None):
    """Load raw FD weights for evaluation using the same H5 module graph and VAE."""
    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml
    from cosmos_framework.inference.common.config import unstructure_config
    from cosmos_framework.inference.model import Cosmos3OmniConfig, Cosmos3OmniModel
    from examples.umift.infer import EdgeFDInference, _structure_runtime_configs

    register_experiment()
    resolved = load_experiment_from_toml(sft_toml, extra_overrides=extra_overrides)
    model_dict = unstructure_config(resolved.model, invalid="ignore")
    cfg = model_dict["config"]
    if (not cfg["action_gen"] or not cfg["vision_gen"] or cfg["sound_gen"] or cfg["ema"]["enabled"]
            or cfg["tokenizer"]["encode_chunk_frames"]["480"] != 4
            or list(cfg["tokenizer"]["encode_exact_durations"]) != [fd.WINDOW_FRAMES]):
        raise ValueError("FD evaluation requires the raw H5 video-action graph")
    checkpoint = Path(checkpoint)
    model_component = checkpoint / "model" if (checkpoint / "model").is_dir() else checkpoint
    parallelism, compile_options, quantization = _structure_runtime_configs(cfg)
    wrapper = Cosmos3OmniModel.from_pretrained_dcp(
        model_component, config=Cosmos3OmniConfig(model=model_dict), parallelism_config=parallelism,
        compile_config=compile_options, quantization_config=quantization,
    )
    wrapper.eval()
    return EdgeFDInference(wrapper), resolved, checkpoint_evidence(wrapper.model, model_component)


@torch.no_grad()
def check_vae_prefix(model, video: torch.Tensor, *, atol: float) -> dict[str, float]:
    """Audit the actual Edge VAE path on H5, H5+truth, and H5+replaced suffix."""
    if video.dtype != torch.uint8 or video.ndim != 4 or video.shape[:2] != (3, fd.WINDOW_FRAMES):
        raise ValueError("the prefix probe expects one uint8 training video")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("prefix tolerance must be nonnegative")

    def encode(pixels, latent_count):
        model.tokenizer_vision_gen.model.clear_encoder_cache()
        pixels = model._normalize_uint8_vision_item(pixels.unsqueeze(0).contiguous())
        latent = model.encode(pixels).float()
        if latent.ndim != 5 or latent.shape[2] != latent_count or not torch.isfinite(latent).all():
            raise RuntimeError("invalid latent output during the FD VAE prefix comparison")
        return latent[:, :, :2]

    clear = model.tokenizer_vision_gen.model.clear_encoder_cache
    try:
        history = encode(video[:, :fd.HISTORY_FRAMES], 2)
        full = encode(video, 6)
        changed = video.clone()
        changed[:, fd.HISTORY_FRAMES:] = 255 - changed[:, fd.HISTORY_FRAMES:]
        replaced = encode(changed, 6)
    finally:
        clear()
    errors = {
        "history_vs_full": (history - full).abs().max().item(),
        "history_vs_replaced": (history - replaced).abs().max().item(),
        "full_vs_replaced": (full - replaced).abs().max().item(),
    }
    if max(errors.values()) > atol:
        raise RuntimeError(f"FD VAE history differs after replacing or removing the true future: {errors}")
    return errors


def fixed_probe_video(batch: dict[str, Any]) -> torch.Tensor:
    video = batch["video"][0]
    if isinstance(video, list):
        video, = video
    if video.ndim == 5 and video.shape[0] == 1:
        video = video[0]
    return video


def fixed_probe_fingerprint(batch: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    tensors = [fixed_probe_video(batch)]
    for key in ("action", "conditioning_fps", "domain_id", "text_token_ids"):
        tensor = batch[key]
        while isinstance(tensor, (tuple, list)):
            tensor, = tensor
        tensors.append(torch.as_tensor(tensor))
    for tensor in tensors:
        digest.update(f"{tensor.dtype}/{tuple(tensor.shape)}:".encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def probe_parameter_digest(model) -> str:
    """Hash local model shards only at the probe save and reload boundaries."""
    from torch.distributed.tensor import DTensor

    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        shard = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        digest.update(f"{name}/{shard.dtype}/{tuple(shard.shape)}:".encode())
        raw = shard.detach().contiguous().reshape(-1).view(torch.uint8)
        for part in raw.split(16 << 20):
            digest.update(part.cpu().numpy())
    return digest.hexdigest()


@torch.no_grad()
def fixed_probe_loss(executor, batch: dict[str, Any], *, seed: int) -> float:
    """Score the actual H5 objective with isolated training state and repeatable noise."""
    from torch.utils._pytree import tree_map_only

    pipeline = executor.pipeline
    device = pipeline.device
    # The configured H5 recipe has no context-parallel training data window.
    if pipeline.parallel_dims is not None and pipeline.parallel_dims.cp_enabled:
        raise ValueError("the FD fixed probe requires the H5 recipe with CP disabled")
    probe = copy.copy(executor)
    probe._update_train_stats = lambda data: None
    probe._optimizer_window_modality_input_presence = None
    probe._optimizer_window_modality_target_presence = None
    missing = object()
    old_poses = getattr(pipeline, "cape_pose_observations", missing)
    # A fresh process can otherwise tune a different convolution for the same frozen VAE.
    with executor.sampling_scope(use_ema=False), torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled, benchmark=False, deterministic=True,
        allow_tf32=torch.backends.cudnn.allow_tf32,
    ):
        try:
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                index = device.index if device.index is not None else torch.cuda.current_device()
                torch.cuda.default_generators[index].manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed % (2**32))
            payload = tree_map_only(torch.Tensor, lambda t: t.to(device, copy=True), copy.deepcopy(batch))
            _, loss = probe.training_step(payload, iteration=0)
        finally:
            if old_poses is missing:
                pipeline.__dict__.pop("cape_pose_observations", None)
            else:
                pipeline.cape_pose_observations = old_poses
    if not torch.isfinite(loss):
        raise RuntimeError("fixed FD probe loss is non-finite")
    return loss.item()
