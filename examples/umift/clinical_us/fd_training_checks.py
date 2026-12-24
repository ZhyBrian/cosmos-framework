# SPDX-License-Identifier: OpenMDW-1.1

"""Checks on the actual Cosmos trainer path, shared by the probe and formal recipe."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.checkpoint.dcp import DistributedCheckpointer
from examples.umift.clinical_us.fd_runtime import (
    check_vae_prefix,
    checkpoint_evidence,
    fixed_probe_fingerprint,
    fixed_probe_loss,
    fixed_probe_video,
    probe_parameter_digest,
)


_PROBE_CHECKPOINT_KEY = "clinical_us_fd_probe_v1"


class FDCheckpointer(DistributedCheckpointer):
    def load(self, model, optimizer=None, scheduler=None, grad_scaler=None, *, on_data_state_loaded=None):
        keys, source = self.keys_to_resume_during_load()
        cfg = self.config_checkpoint
        if (not cfg.strict_resume or cfg.keys_to_skip_loading or cfg.keys_not_to_resume or cfg.load_ema_to_reg
                or source is None or "model" not in keys):
            raise ValueError("FD requires a checkpoint with all raw model weights loaded strictly")
        if source.warm_start and keys != {"model"}:
            raise ValueError("FD warm start may only load the model component")
        evidence = checkpoint_evidence(model, Path(source.path) / "model")
        if torch.distributed.get_rank() == 0:
            print(json.dumps({"fd_dcp": evidence, "warm_start": source.warm_start}), flush=True)
        return super().load(model, optimizer, scheduler, grad_scaler, on_data_state_loaded=on_data_state_loaded)


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class FDUpdateCheck(Callback):
    """Opt-in smoke check at the first optimizer update with a nonzero learning rate."""

    def __init__(
        self, enabled: bool = False, probe_seed: int | None = None,
        prefix_atol: float | None = None, reload_atol: float | None = None,
    ) -> None:
        super().__init__()
        if enabled and (
            type(probe_seed) is not int or probe_seed < 0
            or any(value is None or not math.isfinite(value) or value < 0 for value in (prefix_atol, reload_atol))
        ):
            raise ValueError("the FD probe requires probe_seed, prefix_atol and reload_atol")
        self.enabled = enabled
        self.probe_seed = probe_seed
        self.prefix_atol = prefix_atol
        self.reload_atol = reload_atol
        self.checked = False
        self.snapshot = None
        self.probe_batch = None
        self.probe_state = None
        self._clock = None
        self._windows = 0
        self._updates_at_start = 0

    @staticmethod
    def _emit(data):
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            print(json.dumps(data, allow_nan=False), flush=True)

    def _probe_loss(self, model):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        loss = fixed_probe_loss(self.trainer.executor, self.probe_batch, seed=self.probe_seed + rank)
        mean = torch.tensor(loss, dtype=torch.float64, device=model.device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(mean)
            mean /= torch.distributed.get_world_size()
        return mean.item()

    @staticmethod
    def _parameter_digests(model):
        local = probe_parameter_digest(model)
        if not torch.distributed.is_initialized():
            return [local]
        values = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(values, local)
        return values

    def on_train_start(self, model, iteration=0):
        if not self.enabled:
            return
        self.probe_batch = self.trainer.dataloader_train.fixed_probe_batch()
        signature = fixed_probe_fingerprint(self.probe_batch)
        fingerprints = [signature]
        if torch.distributed.is_initialized():
            fingerprints = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(fingerprints, signature)
        settings = {"fingerprints": fingerprints, "seed": self.probe_seed, "prefix_atol": self.prefix_atol,
                    "reload_atol": self.reload_atol}
        if self.probe_state is None:
            if iteration != 0:
                raise RuntimeError("the resumed FD probe checkpoint has no fixed-batch baseline")
            prefix = check_vae_prefix(model, fixed_probe_video(self.probe_batch), atol=sys.float_info.max)
            names = list(prefix)
            maxima = torch.tensor([prefix[name] for name in names], device=model.device)
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(maxima, op=torch.distributed.ReduceOp.MAX)
            prefix = dict(zip(names, maxima.tolist(), strict=True))
            self._emit({"fd_probe_prefix_max_abs": prefix})
            if max(prefix.values()) > self.prefix_atol:
                raise RuntimeError("FD VAE prefix changed when the future was removed or replaced")
            self.probe_state = {"settings": settings, "baseline": self._probe_loss(model), "prefix_max_abs": prefix}
            self._emit({"fd_probe_initial": {key: value for key, value in self.probe_state.items() if key != "settings"}})
        elif self.probe_state["settings"] != settings:
            raise RuntimeError("the resumed FD probe batch, rank topology or settings changed")
        elif self.probe_state.get("after_iteration") == iteration:
            if "parameter_digests" in self.probe_state:
                same_weights = self._parameter_digests(model) == self.probe_state["parameter_digests"]
                self._emit({"fd_reload_parameters_equal": same_weights})
                if not same_weights:
                    raise RuntimeError("FD parameter shards changed after reload")
            reloaded = self._probe_loss(model)
            delta = abs(reloaded - self.probe_state["after"])
            self._emit({"fd_probe_reload": {"iteration": iteration, "loss": reloaded, "abs_delta": delta}})
            if delta > self.reload_atol:
                raise RuntimeError("the reloaded FD probe loss differs from the saved measurement")
        if model.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(model.device)

    def on_load_checkpoint(self, model, state_dict):
        if self.enabled and _PROBE_CHECKPOINT_KEY in state_dict:
            self.probe_state = json.loads(state_dict[_PROBE_CHECKPOINT_KEY])
            self.checked = self.probe_state["gradient_update_checked"]

    def on_save_checkpoint_start(self, model, iteration=0):
        if (self.enabled and iteration == self.trainer.max_iterations
                and self.probe_state.get("after_iteration") != iteration):
            self._finish_probe(model, iteration)

    def on_save_checkpoint(self, model, state_dict):
        if self.enabled and self.probe_state is not None:
            self.probe_state["gradient_update_checked"] = self.checked
            state_dict["trainer"][_PROBE_CHECKPOINT_KEY] = json.dumps(self.probe_state, allow_nan=False)

    def _finish_probe(self, model, iteration):
        if not self.checked:
            raise RuntimeError("FD update check never observed a nonzero-learning-rate optimizer step")
        loss = self._probe_loss(model)
        self.probe_state.update(
            after=loss, after_iteration=iteration, parameter_digests=self._parameter_digests(model),
        )
        self._emit({"fd_probe_final": {"iteration": iteration, "before": self.probe_state["baseline"],
                                      "after": loss, "change": loss - self.probe_state["baseline"]}})

    def on_before_dataloading(self, iteration=0):
        if self._clock is None:
            self._clock = time.perf_counter()
            self._updates_at_start = self.trainer.optimizer_steps

    def on_training_step_batch_end(self, model, data_batch, output_batch, loss, iteration=0):
        self._windows += 1
        if self.trainer.grad_accum_iter:
            return
        completed = self.trainer.iteration
        frequency = self.config.trainer.logging_iter
        if completed % frequency and completed != self.trainer.max_iterations:
            return
        cuda = model.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(model.device)
        spans = torch.tensor(
            [time.perf_counter() - self._clock,
             torch.cuda.max_memory_allocated(model.device) if cuda else 0,
             torch.cuda.max_memory_reserved(model.device) if cuda else 0],
            dtype=torch.float64, device=model.device,
        )
        world_size = 1
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(spans, op=torch.distributed.ReduceOp.MAX)
            world_size = torch.distributed.get_world_size()
        elapsed, allocated, reserved = spans.tolist()
        self._emit({"fd_performance": {
            "iteration": completed, "wall_s": elapsed, "windows": self._windows * world_size,
            "windows_per_s": self._windows * world_size / elapsed,
            "applied_updates_per_s": (self.trainer.optimizer_steps - self._updates_at_start) / elapsed,
            "peak_allocated_gib": allocated / (1024**3) if cuda else None,
            "peak_reserved_gib": reserved / (1024**3) if cuda else None,
        }})
        self._clock = None
        self._windows = 0

    def on_before_optimizer_step(self, model, optimizer, scheduler, grad_scaler, iteration=0):
        if not self.enabled or self.checked:
            return
        trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
        frozen = {name: param for name, param in model.named_parameters() if not param.requires_grad}
        if any(param.grad is not None for param in frozen.values()):
            raise RuntimeError("a frozen FD parameter received a gradient")
        lr = max(group["lr"] for inner in optimizer.optimizers for group in inner.param_groups)
        if lr <= 0:
            return
        action_grad = torch.zeros((), device=next(iter(trainable.values())).device)
        video_grad = torch.zeros_like(action_grad)
        selected = {}
        for name, param in trainable.items():
            parts = name.split(".")
            if not set(parts).intersection(("action2llm", "action_modality_embed", "llm2vae")) or param.grad is None:
                continue
            grad = _local(param.grad).detach().float()
            norm = grad.square().sum()
            if "llm2vae" in parts:
                video_grad += norm
            else:
                action_grad += norm
            selected[name] = _local(param).detach().clone()
        norms = torch.stack((action_grad, video_grad))
        torch.distributed.all_reduce(norms)
        if not torch.isfinite(norms).all() or not (norms > 0).all():
            raise RuntimeError("FD needs finite nonzero video and action-input gradients")
        self.snapshot = selected, {name: param._version for name, param in frozen.items()}
        if torch.distributed.get_rank() == 0:
            print(json.dumps({"fd_iteration": iteration, "fd_grad_l2": norms.sqrt().tolist()}), flush=True)

    def on_before_zero_grad(self, model, optimizer, scheduler, iteration=0):
        if self.snapshot is None:
            return
        selected, frozen_versions = self.snapshot
        parameters = dict(model.named_parameters())
        changed = sum(not torch.equal(_local(parameters[name]), previous) for name, previous in selected.items())
        frozen_changed = sum(parameters[name]._version != version for name, version in frozen_versions.items())
        totals = torch.tensor([changed, frozen_changed], device=next(iter(parameters.values())).device)
        torch.distributed.all_reduce(totals)
        if totals[0] == 0 or totals[1] != 0:
            raise RuntimeError("FD update did not move trainable projections with all frozen parameters intact")
        if torch.distributed.get_rank() == 0:
            print(json.dumps({"fd_iteration": iteration, "fd_changed_projection_shards": int(totals[0]),
                              "fd_changed_frozen_shards": int(totals[1])}), flush=True)
        self.snapshot = None
        self.checked = True

    def on_train_end(self, model, iteration=0):
        if self.enabled and iteration == self.trainer.max_iterations:
            if self.probe_state.get("after_iteration") != iteration:
                self._finish_probe(model, iteration)
