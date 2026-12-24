# SPDX-License-Identifier: OpenMDW-1.1

"""E0 checks for the UMI-FT Cosmos3-Edge forward-dynamics experiment.

No subcommand enters the trainer loop. ``attention`` is a one-GPU SM86 BF16
ordinary-varlen NATTEN forward/backward probe. ``config`` is CPU-only.
``model`` performs exact config/model/optimizer/checkpoint construction under
torchrun, then exits before loading data or taking an optimizer step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterable


EXPECTED_OPTIMIZER_KEYS = [
    "moe_gen", "time_embedder", "vae2llm", "llm2vae",
    "action2llm", "llm2action", "action_modality_embed",
]
ACTION_LR_KEYS = ["action2llm", "llm2action", "action_modality_embed"]
EDGE_REVISION = "a9d944e2c6a1bf9f48b92ad16348e70c5f1836ba"


def _fp32(value: float) -> float:
    return struct.unpack("!f", struct.pack("!f", value))[0]


_LR_GROUPS = {
    "base": (1e-5, {1e-5, _fp32(1e-5)}),
    "action": (5e-5, {5e-5, _fp32(5e-5)}),
}


def _get(obj: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        obj = obj[part] if isinstance(obj, dict) else getattr(obj, part)
    return obj


def _expect(config: Any, dotted: str, expected: Any) -> None:
    actual = _get(config, dotted)
    assert actual == expected, f"{dotted}: expected {expected!r}, got {actual!r}"


def validate_local_artifacts(*, dcp: Path, hf_snapshot: Path, vae: Path) -> dict[str, str]:
    """Fail before CUDA init if any model input is not an explicit local artifact."""
    resolved: dict[str, str] = {}
    for label, value, kind in (("dcp", dcp, "dir"), ("hf_snapshot", hf_snapshot, "dir"), ("vae", vae, "file")):
        raw = str(value)
        if "://" in raw or not value.is_absolute():
            raise ValueError(f"{label} must be an absolute local filesystem path, got {raw!r}")
        if kind == "dir" and not value.is_dir():
            raise FileNotFoundError(f"{label} directory not found: {value}")
        if kind == "file" and not value.is_file():
            raise FileNotFoundError(f"{label} file not found: {value}")
        resolved[label] = str(value.resolve())

    for required in ("config.json", "tokenizer.json"):
        if not (hf_snapshot / required).is_file():
            raise FileNotFoundError(f"Edge HF snapshot lacks {required}: {hf_snapshot}")
    if hf_snapshot.name != EDGE_REVISION:
        raise ValueError(f"Edge HF snapshot directory must identify fixed revision {EDGE_REVISION}, got {hf_snapshot.name!r}")
    if not (dcp / "model" / ".metadata").is_file():
        raise FileNotFoundError(
            f"training warm-start expects an iteration/conversion root containing model/.metadata: {dcp}"
        )
    return resolved


def assert_edge_fd_config(config: Any) -> dict[str, Any]:
    checks = {
        "model.config.action_gen": True,
        "model.config.vision_gen": True,
        "model.config.sound_gen": False,
        "model.config.joint_attn_implementation": "two_way",
        "model.config.resolution": "256",
        "model.config.precision": "bfloat16",
        "model.config.state_ch": 48,
        "model.config.max_action_dim": 64,
        "model.config.diffusion_expert_config.load_weights_from_pretrained": False,
        "model.config.tokenizer.encode_exact_durations": [17],
        "model.config.compile.enabled": False,
        "model.config.ema.enabled": False,
        "model.config.activation_checkpointing.mode": "selective",
        "model.config.parallelism.data_parallel_shard_degree": 4,
        "model.config.parallelism.data_parallel_replicate_degree": 1,
        "model.config.parallelism.fsdp_master_dtype": "float32",
        "model.config.parallelism.fsdp_reduce_dtype": "bfloat16",
        "optimizer.lr": 1e-5,
        "optimizer.betas": [0.9, 0.99],
        "optimizer.eps": 1e-8,
        "optimizer.weight_decay": 0.05,
        "optimizer.keys_to_select": EXPECTED_OPTIMIZER_KEYS,
        "scheduler.cycle_lengths": [1000],
        "scheduler.warm_up_steps": [100],
        "scheduler.f_max": [1.0],
        "scheduler.f_min": [0.1],
        "scheduler.f_start": [0.0],
        "trainer.grad_accum_iter": 4,
        "trainer.straggler_detection.enabled": False,
        "checkpoint.load_training_state": False,
        "checkpoint.strict_resume": True,
        "dataloader_train.max_samples_per_batch": 1,
        "dataloader_train.max_sequence_length": None,
    }
    for dotted, expected in checks.items():
        _expect(config, dotted, expected)
    for key in ACTION_LR_KEYS:
        _expect(config, f"optimizer.lr_multipliers.{key}", 5.0)
    tokenizer_source = str(_get(config, "model.config.vlm_config.tokenizer.tokenizer_type"))
    assert Path(tokenizer_source).is_absolute(), f"Edge tokenizer source must be local absolute path: {tokenizer_source}"
    assert Path(tokenizer_source).name == EDGE_REVISION, (
        f"Edge tokenizer source must be fixed revision {EDGE_REVISION}, got {tokenizer_source}"
    )
    return {
        "max_optimizer_updates": int(_get(config, "trainer.max_iter")),
        "microbatches_per_rank_per_update": 4,
        "world_size": 4,
        "global_samples_per_update": 16,
    }


def summarize_optimizer(
    named_parameters: Iterable[tuple[str, Any]],
    param_groups: Iterable[dict[str, Any]],
    *,
    finite_check: Callable[[Any], bool] | None = None,
) -> dict[str, Any]:
    named = list(named_parameters)
    trainable = [(name, p) for name, p in named if p.requires_grad]
    unexpected = [name for name, _ in trainable if not any(key in name for key in EXPECTED_OPTIMIZER_KEYS)]
    assert not unexpected, f"trainable params outside optimizer contract: {unexpected[:20]}"
    missing_families = [key for key in EXPECTED_OPTIMIZER_KEYS if not any(key in name for name, _ in trainable)]
    assert not missing_families, f"optimizer parameter families absent: {missing_families}"

    trainable_by_id = {id(parameter): name for name, parameter in trainable}
    assert len(trainable_by_id) == len(trainable), "duplicate parameter object in named_parameters"

    lr_elements: dict[str, int] = {}
    current_lrs: list[float] = []
    lr_groups: list[dict[str, Any]] = []
    optimized: set[int] = set()
    for group_index, group in enumerate(param_groups):
        current_lrs.append(float(group["lr"]))
        # LambdaLR applies f_start=0 during construction.  initial_lr is the
        # configured peak/base LR and is therefore the value whose grouping
        # proves the 1x/5x optimizer contract.
        actual_lr = float(group.get("initial_lr", group["lr"]))
        matches = [name for name, (_, aliases) in _LR_GROUPS.items() if actual_lr in aliases]
        assert len(matches) == 1, f"unexpected optimizer LR {actual_lr}"
        canonical_group = matches[0]
        canonical_lr = _LR_GROUPS[canonical_group][0]
        group_elements = 0
        for parameter in group["params"]:
            parameter_id = id(parameter)
            assert parameter_id in trainable_by_id, (
                f"optimizer group {group_index} contains unknown or frozen parameter"
            )
            name = trainable_by_id[parameter_id]
            assert parameter_id not in optimized, f"optimizer parameter appears more than once: {name}"
            optimized.add(parameter_id)
            expected_group = "action" if any(key in name for key in ACTION_LR_KEYS) else "base"
            assert canonical_group == expected_group, (
                f"parameter {name} expected {expected_group} LR group, got {canonical_group}"
            )
            group_elements += int(parameter.numel())
        key = f"{canonical_lr:g}"
        lr_elements[key] = lr_elements.get(key, 0) + group_elements
        lr_groups.append({
            "canonical_group": canonical_group,
            "canonical_lr": canonical_lr,
            "actual_lr": actual_lr,
            "current_lr": current_lrs[-1],
            "parameter_tensors": len(group["params"]),
            "elements": group_elements,
        })
    missing_optimizer_params = [name for name, parameter in trainable if id(parameter) not in optimized]
    assert not missing_optimizer_params, f"trainable params absent from optimizer: {missing_optimizer_params[:20]}"
    assert set(lr_elements) == {"1e-05", "5e-05"}, f"expected base/action LR groups, got {lr_elements}"

    if finite_check is not None:
        nonfinite = [name for name, p in trainable if p.grad is not None and not finite_check(p.grad)]
        assert not nonfinite, f"non-finite gradients: {nonfinite[:20]}"
    return {
        "parameter_tensors": len(named),
        "trainable_tensors": len(trainable),
        "trainable_elements": sum(int(p.numel()) for _, p in trainable),
        "lr_group_elements": lr_elements,
        "lr_groups": lr_groups,
        "current_lrs": current_lrs,
    }


def assert_resume_rng_metadata(source: Any, *, rank: int) -> str:
    """Prove that a full resume contains the RNG leaf consumed by DCP.load."""
    from torch.distributed.checkpoint.filesystem import FileSystemReader

    trainer_path = Path(source.path) / "trainer"
    metadata = FileSystemReader(str(trainer_path)).read_metadata()
    rng_key = f"rng_state_{rank}"
    keys = metadata.state_dict_metadata
    assert any(key == rng_key or key.startswith(f"{rng_key}.") for key in keys), (
        f"resume trainer metadata lacks {rng_key}: {trainer_path}"
    )
    return rng_key


def assert_checkpoint_source(resume_keys: set[str], source: Any, expected: str) -> dict[str, Any]:
    assert source is not None, f"expected {expected} checkpoint source, got none"
    actual = "warmstart" if source.warm_start else "resume"
    assert actual == expected, f"expected {expected} checkpoint source, got {actual}: {source.path}"
    expected_keys = {"model"} if expected == "warmstart" else {"model", "optim", "scheduler", "trainer", "dataloader"}
    assert set(resume_keys) == expected_keys, f"{actual} expected keys {sorted(expected_keys)}, got {sorted(resume_keys)}"
    return {"kind": actual, "path": str(source.path), "keys": sorted(resume_keys)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment_report(artifacts: dict[str, str] | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {
        "python": sys.version,
        "platform": platform.platform(),
        "env": {key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
            "COSMOS_ATTN_BACKENDS", "COSMOS_ATTN_BACKENDS_MULTIDIM",
        )},
    }
    try:
        import torch
        report["torch"] = torch.__version__
        report["cuda_runtime"] = torch.version.cuda
        report["cuda_devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        report["cuda_capabilities"] = [list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())]
    except Exception as exc:
        report["torch_error"] = repr(exc)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        )
        report["nvidia_smi"] = result.stdout.strip().splitlines()
    except Exception as exc:
        report["nvidia_smi_error"] = repr(exc)
    if artifacts:
        report["artifacts"] = artifacts
        hf = Path(artifacts["hf_snapshot"])
        vae = Path(artifacts["vae"])
        report["artifact_hashes"] = {
            "dcp_model_metadata": _sha256(Path(artifacts["dcp"]) / "model" / ".metadata"),
            "hf_config.json": _sha256(hf / "config.json"),
            "hf_tokenizer.json": _sha256(hf / "tokenizer.json"),
            "vae": _sha256(vae),
        }
    return report


def _offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _load_config(args: argparse.Namespace, artifacts: dict[str, str]) -> Any:
    _offline_env()
    os.environ["BASE_CHECKPOINT_PATH"] = artifacts["dcp"]
    os.environ["WAN_VAE_PATH"] = artifacts["vae"]
    os.environ["EDGE_HF_SNAPSHOT_PATH"] = artifacts["hf_snapshot"]
    os.environ.setdefault("DATASET_PATH", "/data/cosmos_datasets/umift_us_all_source_308f4d46.zarr")
    from cosmos_framework.configs.toml_config.sft_config import load_experiment_from_toml
    config = load_experiment_from_toml(args.toml)
    return config


def run_config(args: argparse.Namespace) -> dict[str, Any]:
    artifacts = validate_local_artifacts(dcp=args.dcp, hf_snapshot=args.hf_snapshot, vae=args.vae)
    config = _load_config(args, artifacts)
    return {"config": assert_edge_fd_config(config), "environment": environment_report(artifacts)}


def run_attention() -> dict[str, Any]:
    os.environ["COSMOS_ATTN_BACKENDS"] = "natten"
    assert "COSMOS_ATTN_BACKENDS_MULTIDIM" not in os.environ, "unset COSMOS_ATTN_BACKENDS_MULTIDIM for ordinary varlen"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0", (
        "attention probe requires the caller to set CUDA_VISIBLE_DEVICES=0 exactly"
    )
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    assert torch.cuda.is_available(), "CUDA is unavailable"
    assert torch.cuda.device_count() == 1, "run as CUDA_VISIBLE_DEVICES=0; attention probe requires exactly one visible GPU"
    capability = torch.cuda.get_device_capability(0)
    assert capability == (8, 6), f"expected A40 SM86, got SM{capability[0]}{capability[1]}"
    assert torch.cuda.is_bf16_supported(), "SM86 runtime reports BF16 unsupported"

    from cosmos_framework.model.attention import attention
    from cosmos_framework.model.attention.varlen import generate_varlen_parameters
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    q_ref = torch.randn(1, 11, 4, 64, device=device, dtype=torch.float32, requires_grad=True)
    k_ref = torch.randn(1, 11, 4, 64, device=device, dtype=torch.float32, requires_grad=True)
    v_ref = torch.randn(1, 11, 4, 64, device=device, dtype=torch.float32, requires_grad=True)
    q = q_ref.detach().to(torch.bfloat16).requires_grad_()
    k = k_ref.detach().to(torch.bfloat16).requires_grad_()
    v = v_ref.detach().to(torch.bfloat16).requires_grad_()
    lengths = torch.tensor([5, 6], device=device, dtype=torch.int32)
    cu_q, cu_k, max_q, max_k = generate_varlen_parameters(q, k, v, lengths, lengths)
    output = attention(
        q, k, v,
        cumulative_seqlen_Q=cu_q, cumulative_seqlen_KV=cu_k,
        max_seqlen_Q=max_q, max_seqlen_KV=max_k,
        backend="natten",
    )
    assert isinstance(output, torch.Tensor) and output.shape == q.shape
    assert torch.isfinite(output).all().item(), "NATTEN forward produced non-finite values"
    output.float().square().mean().backward()

    reference_segments = []
    start = 0
    with sdpa_kernel(SDPBackend.MATH):
        for length in lengths.tolist():
            stop = start + int(length)
            reference_segments.append(
                F.scaled_dot_product_attention(
                    q_ref[:, start:stop].transpose(1, 2),
                    k_ref[:, start:stop].transpose(1, 2),
                    v_ref[:, start:stop].transpose(1, 2),
                    dropout_p=0.0,
                    is_causal=False,
                ).transpose(1, 2)
            )
            start = stop
    reference = torch.cat(reference_segments, dim=1)
    reference.square().mean().backward()

    def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
        delta = actual.detach().float() - expected.detach().float()
        expected_norm = torch.linalg.vector_norm(expected.detach().float()).clamp_min(1.0e-12)
        return {
            "rmse": float(delta.square().mean().sqrt().item()),
            "relative_l2": float((torch.linalg.vector_norm(delta) / expected_norm).item()),
            "max_abs": float(delta.abs().max().item()),
        }

    comparisons = {"output": metrics(output, reference)}
    tolerances = {
        "output": {"relative_l2": 0.03, "max_abs": 0.05},
        "gradient": {"relative_l2": 0.08, "max_abs": 0.01},
    }
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all().item(), f"{name} grad is non-finite"
        assert tensor.grad.abs().sum().item() > 0, f"{name} grad is all zero"
        reference_tensor = {"q": q_ref, "k": k_ref, "v": v_ref}[name]
        assert reference_tensor.grad is not None
        comparisons[f"{name}_grad"] = metrics(tensor.grad, reference_tensor.grad)
    for name, result in comparisons.items():
        limit = tolerances["output" if name == "output" else "gradient"]
        assert result["relative_l2"] <= limit["relative_l2"], f"{name} relative L2 mismatch: {result}"
        assert result["max_abs"] <= limit["max_abs"], f"{name} max-abs mismatch: {result}"
    return {"device": torch.cuda.get_device_name(0), "capability": list(capability), "dtype": "bfloat16",
            "backend": "natten", "layout": "ordinary_varlen_1d", "segments": [5, 6], "finite_grads": True,
            "reference": "per-segment torch FP32 scaled_dot_product_attention (MATH backend)",
            "comparisons": comparisons, "tolerances": tolerances}


def run_model(args: argparse.Namespace) -> dict[str, Any]:
    artifacts = validate_local_artifacts(dcp=args.dcp, hf_snapshot=args.hf_snapshot, vae=args.vae)
    config = _load_config(args, artifacts)
    config_report = assert_edge_fd_config(config)
    import torch
    from cosmos_framework.parallelism import context as distributed
    from cosmos_framework.runtime.launch import init_runtime
    from cosmos_framework.runtime.launch.context_managers import distributed_init, model_init
    from cosmos_framework.utils.lazy_config import instantiate

    with distributed_init():
        distributed.init()
    assert torch.distributed.get_world_size() == 4, "model preflight requires torchrun --nproc_per_node=4"
    config.validate()
    config.freeze()
    init_runtime(config)
    trainer = config.trainer.type(config)
    resume_keys, source = trainer.checkpointer.keys_to_resume_during_load()
    checkpoint_report = assert_checkpoint_source(set(resume_keys), source, args.expect_load)
    with model_init():
        model = instantiate(config.model)
    executor = instantiate(config.executor, pipeline=model)
    model = model.to("cuda", memory_format=config.trainer.memory_format)
    executor.on_train_start(config.trainer.memory_format)
    trainer.callbacks.on_optimizer_init_start()
    optimizer, scheduler = executor.init_optimizer_scheduler(config.optimizer, config.scheduler)
    scaler = torch.amp.GradScaler("cuda", **config.trainer.grad_scaler_args)
    trainer.callbacks.on_optimizer_init_end()
    rng_key = None
    if args.expect_load == "resume":
        rng_key = assert_resume_rng_metadata(source, rank=torch.distributed.get_rank())
    loaded_iteration = trainer.checkpointer.load(model, optimizer, scheduler, scaler)
    inner_optimizers = list(optimizer.optimizers) if hasattr(optimizer, "optimizers") else [optimizer]
    param_groups = [group for inner in inner_optimizers for group in inner.param_groups]
    optimizer_report = summarize_optimizer(
        model.net.named_parameters(), param_groups,
        finite_check=lambda grad: bool(torch.isfinite(grad).all().item()),
    )
    checkpoint_report["rng_key"] = rng_key
    return {"config": config_report, "checkpoint": checkpoint_report, "optimizer": optimizer_report,
            "loaded_iteration": int(loaded_iteration), "environment": environment_report(artifacts)}


def _artifact_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--toml", type=Path, required=True)
    parser.add_argument("--dcp", type=Path, required=True)
    parser.add_argument("--hf-snapshot", type=Path, required=True)
    parser.add_argument("--vae", type=Path, required=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    _artifact_args(sub.add_parser("config", help="CPU compose and offline-artifact check"))
    sub.add_parser("attention", help="single-GPU SM86 BF16 ordinary-varlen NATTEN probe")
    model_parser = sub.add_parser("model", help="4-rank model/DCP/optimizer construction; no training")
    _artifact_args(model_parser)
    model_parser.add_argument("--expect-load", choices=("warmstart", "resume"), default="warmstart")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    report = run_attention() if args.command == "attention" else (run_config(args) if args.command == "config" else run_model(args))
    payload = json.dumps(report, indent=2, sort_keys=True)
    is_primary = int(os.environ.get("RANK", "0")) == 0
    if is_primary:
        print(payload)
    if args.json_out and is_primary:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
