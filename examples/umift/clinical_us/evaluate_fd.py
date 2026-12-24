# SPDX-License-Identifier: OpenMDW-1.1

"""Offline US-1 inference on explicitly selected anonymous clinical windows.

Run via torchrun with the rank count required by the supplied FD training recipe.
Probe mode reloads one local DCP. Short and long benchmark modes consume a
separate, explicit case list and write an aggregate JSON report to stdout.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from examples.umift.clinical_us import fd, fd_runtime
from examples.umift.clinical_us.data import WindowRef
from examples.umift.clinical_us.rollout import static_actions

SAMPLING_STEPS = 30


@dataclass(frozen=True)
class Settings:
    fps: float
    domain_id: int
    pad_multiple: int
    resize_long_edge: int | None


def _rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_initialized() else int(os.environ.get("RANK", 0))


def _barrier() -> None:
    import torch.distributed as dist

    if dist.is_initialized():
        dist.barrier()


def _release_model() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _dcp_metadata(path: Path) -> Path:
    component = path / "model" if (path / "model").is_dir() else path
    metadata = component / ".metadata"
    if not metadata.is_file():
        raise ValueError("A local DCP or iteration root with a model component is required.")
    return metadata


def _make_predictor(model, resolved, settings: Settings) -> Callable:
    if model.config.rectified_flow_inference_config.scheduler_type != "unipc":
        raise ValueError("The resolved clinical FD model must use UniPC.")
    tokenize = fd_runtime.make_tokenizer(resolved.model.config.vlm_config.tokenizer)
    prepare = partial(
        fd_runtime.prepare_video, pad_multiple=settings.pad_multiple, resize_long_edge=settings.resize_long_edge,
    )

    def predict(history, normalized_actions, seed, *, rounded=True):
        try:
            prediction = fd.predict(
                model, history, normalized_actions,
                prepare=prepare, restore=fd_runtime.restore_video, tokenize=tokenize,
                fps=settings.fps, domain_id=settings.domain_id, noise_seed=int(seed), num_steps=SAMPLING_STEPS,
            )
        except ValueError as exc:
            raise RuntimeError("The FD model returned an invalid video or control response.") from exc
        pixels = prediction.detach().float().cpu().numpy() * 255.0
        expected = (fd.FUTURE_FRAMES, *history.shape[-2:])
        if pixels.shape != expected or not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels > 255)):
            raise RuntimeError("The FD model returned pixels outside the native video contract.")
        return np.rint(pixels).astype(np.uint8) if rounded else pixels

    return predict


@contextmanager
def _loaded_predictor(toml: Path, checkpoint: Path, settings: Settings):
    model, resolved, evidence = fd_runtime.load_model(toml, checkpoint)
    predictor = None
    try:
        predictor = _make_predictor(model, resolved, settings)
        yield predictor, evidence
    finally:
        del predictor, model, resolved
        _release_model()


def _get_manifest(path: Path, split: str) -> tuple[Any, tuple, dict]:
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("split") != split:
        raise ValueError("The requested split differs from the manifest.")
    if any(item.get("normal_index_row") is not None for item in spec["selections"]):
        raise ValueError("This evaluation accepts only anonymized derived takes.")
    root = Path(spec["root"])
    if not root.is_absolute() or not root.is_dir() or (root / "index" / "sequences.jsonl").exists():
        raise ValueError("Specify an absolute local root of unpacked anonymous takes.")
    source, windows = fd.load_manifest(path)
    if not windows or len(set(windows)) != len(windows):
        raise ValueError("The manifest must contain unique approved windows.")
    groups = spec.get("groups", {})
    selected = {take["take_id"] for take in spec["selections"]}
    if split != "train" and (
        set(groups) != selected or any(not isinstance(group, str) or not group for group in groups.values())
    ):
        raise ValueError("Evaluation takes require complete anonymous patient group assignments in the manifest.")
    return source, windows, groups


def _settings(args) -> Settings:
    if not np.isfinite(args.fps) or args.fps <= 0 or args.domain_id < 0:
        raise ValueError("Specify the training recipe's positive FPS and nonnegative domain ID.")
    if args.pad_multiple < 32 or args.pad_multiple % 32:
        raise ValueError("FD pad multiple must be a positive multiple of 32.")
    if args.resize_long_edge is not None and args.resize_long_edge <= 0:
        raise ValueError("Resize length must be positive when supplied.")
    return Settings(args.fps, args.domain_id, args.pad_multiple, args.resize_long_edge)


def _set_local_model_env(args, settings: Settings) -> None:
    os.environ.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WAN_VAE_PATH": str(args.vae.resolve(strict=True)),
        "EDGE_HF_SNAPSHOT_PATH": str(args.edge_hf_snapshot.resolve(strict=True)),
        "BASE_CHECKPOINT_PATH": str(args.base_checkpoint.resolve(strict=True)),
        "US_FD_MANIFEST": str(args.manifest.resolve(strict=True)),
        "US_FD_FPS": str(settings.fps),
        "US_FD_DOMAIN_ID": str(settings.domain_id),
        "US_FD_PAD_MULTIPLE": str(settings.pad_multiple),
        "US_FD_RESIZE_LONG_EDGE": "null" if settings.resize_long_edge is None else str(settings.resize_long_edge),
    })


def _validate_seeds(seeds: list[int]) -> None:
    if len(seeds) not in (1, 3) or len(set(seeds)) != len(seeds) or not all(0 <= s < 2**32 for s in seeds):
        raise ValueError("Specify one or three distinct unsigned 32-bit sampling seeds.")


def probe(args, settings: Settings) -> dict:
    """Measure an action response with the same history and noise, then reload the DCP."""
    _validate_seeds([args.seed])
    if any(not np.isfinite(v) or v < 0 for v in (args.reload_atol_8bit, args.min_action_mae_8bit)):
        raise ValueError("Probe thresholds must be finite and nonnegative.")
    source, windows, _ = _get_manifest(args.manifest, "train")
    if not 0 <= args.window_index < len(windows):
        raise ValueError("Probe window index falls outside the approved training manifest.")
    ref = windows[args.window_index]
    physical, dt = source.read_recorded_trajectory(ref)
    recorded = source.read_inference(ref, physical_actions=physical, action_dt_s=dt)
    stationary = source.normalize_actions(static_actions(fd.FUTURE_FRAMES))
    history = recorded.history.copy()
    if np.array_equal(recorded.actions, stationary):
        raise ValueError("Select a training window whose recorded motion differs from physical static motion.")

    # Explicitly release each closure before constructing the next sharded model.
    with _loaded_predictor(args.sft_toml, args.checkpoint, settings) as (predict, initial_evidence):
        correct = predict(history, recorded.actions, args.seed, rounded=False)
        static = predict(history, stationary, args.seed, rounded=False)
        del predict
    _barrier()
    with _loaded_predictor(args.sft_toml, args.checkpoint, settings) as (predict, reloaded_evidence):
        reloaded = predict(history, recorded.actions, args.seed, rounded=False)
        del predict
    action_mae = float(np.mean(np.abs(correct - static), dtype=np.float64))
    reload_max = float(np.max(np.abs(correct - reloaded)))
    import torch
    import torch.distributed as dist

    same_evidence = initial_evidence == reloaded_evidence
    if dist.is_initialized():
        device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else "cpu"
        # MAX yields the worst reload, lowest action response, and any metadata mismatch.
        checks = torch.tensor([reload_max, -action_mae, float(not same_evidence)], dtype=torch.float64, device=device)
        dist.all_reduce(checks, op=dist.ReduceOp.MAX)
        reload_max, neg_action_mae, evidence_mismatch = checks.tolist()
        action_mae = -neg_action_mae
        same_evidence = not bool(evidence_mismatch)
    return {
        "split": "train", "window_index": args.window_index, "seed": args.seed,
        "sampler": "UniPC", "steps": SAMPLING_STEPS,
        "duration_s": float(sum(dt)), "prediction_shape": list(correct.shape),
        "action_mae_8bit": action_mae, "min_action_mae_8bit": args.min_action_mae_8bit,
        "action_response_passed": action_mae > args.min_action_mae_8bit,
        "reload_max_abs_8bit": reload_max, "reload_atol_8bit": args.reload_atol_8bit,
        "reload_passed": reload_max <= args.reload_atol_8bit and same_evidence,
        "settings": asdict(settings),
        "checkpoint_metadata_sha256": hashlib.sha256(_dcp_metadata(args.checkpoint).read_bytes()).hexdigest(),
        "checkpoint_evidence": initial_evidence,
    }


def _cases(path, mode, split, windows, groups):
    from examples.umift.clinical_us.benchmark import LongCase

    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("split") != split:
        raise ValueError("The case roster split differs from the requested split.")
    if mode == "short":
        items = tuple(WindowRef(row["take_id"], row["start"]) for row in spec["windows"])
        if any(type(item.start) is not int for item in items) or not set(items).issubset(windows):
            raise ValueError("The short case roster must use approved manifest windows.")
    else:
        items = tuple(LongCase(row["take_id"], row["segment_start"], row["percent"]) for row in spec["long_cases"])
        if any(
            item.take_id not in groups or type(item.segment_start) is not int or item.segment_start < 0
            or type(item.percent) is not int or item.percent not in (0, 33, 67) for item in items
        ):
            raise ValueError("The long case roster must select approved takes and 0/33/67 percent starts.")
    if not items or len(set(items)) != len(items):
        raise ValueError("The case roster needs at least one unique case.")
    return items


def _output_directory(path: Path) -> Path:
    root = path.resolve(strict=True)
    nas = Path.home() / "nas"
    if not root.is_dir() or (root.is_relative_to(nas) and not nas.is_mount()):
        raise ValueError("The authorized private output directory is unavailable.")
    return root


def _cache_path(cache: Path, history, actions, seed: int) -> Path:
    digest = hashlib.sha256(str(seed).encode("ascii"))
    for value in (history, actions):
        value = np.ascontiguousarray(value)
        digest.update(str((value.dtype.str, value.shape)).encode("ascii"))
        digest.update(value.data)
    return cache / (digest.hexdigest() + ".npy")


@contextmanager
def _reference_predictions(args, settings: Settings, run: Callable, cases):
    if args.reference_checkpoint is None:
        yield None
        return
    if args.base_cache_root is None:
        raise ValueError("A baseline run requires an explicitly authorized private temporary cache directory.")
    _dcp_metadata(args.reference_checkpoint)
    # Per-rank directories maintain local feedback reads. TemporaryDirectory removes all predictions at exit.
    with tempfile.TemporaryDirectory(prefix="us-fd-reference-", dir=_output_directory(args.base_cache_root)) as folder:
        cache = Path(folder)
        with _loaded_predictor(args.sft_toml, args.reference_checkpoint, settings) as (predict, _):
            def remember(history, actions, seed):
                path = _cache_path(cache, history, actions, seed)
                # Still forward on every rank for each request, even if one cache already has it.
                video = predict(history, actions, seed)
                with path.open("wb") as stream:
                    np.save(stream, video, allow_pickle=False)
                return video

            for _ in run(cases, predictor=remember, base_only=True):
                pass
            del remember, predict
        _barrier()

        def recall(history, actions, seed):
            try:
                return np.load(_cache_path(cache, history, actions, seed), allow_pickle=False)
            except (OSError, ValueError) as exc:
                raise RuntimeError("The matched baseline prediction is unavailable.") from exc

        yield recall


@contextmanager
def _review(args, cases):
    if args.review_dir is None:
        if args.review_case_index:
            raise ValueError("Explicit review case indices require a private review directory.")
        yield None
        return
    indexes = args.review_case_index or []
    if not indexes or len(set(indexes)) != len(indexes) or any(not 0 <= i < len(cases) for i in indexes):
        raise ValueError("Choose unique, explicit zero-based case positions for review.")
    selected = {cases[i]: i for i in indexes}
    root = _output_directory(args.review_dir)

    with ExitStack() as active:
        append = None

        def sink(block):
            nonlocal append
            from examples.umift.clinical_us.evaluation import long_review, render_six_panel

            if _rank() != 0:
                return
            if block.index == 0:
                active.close()
                append = None
            if block.case not in selected:
                return
            # Only the roster index and noise seed are used for filenames.
            path = root / f"case-{selected[block.case]:06d}-seed-{block.seed}.mp4"
            if args.mode == "short":
                render_six_panel(path, output_root=root, elapsed_s=block.elapsed_s, **block.panels)
                return
            if block.index == 0:
                append = active.enter_context(long_review(path, output_root=root))
            append(block)

        yield sink


def _write_scores(path, results, cases, groups):
    """Keep frame metrics for CPU reanalysis without exporting IDs, image arrays or paths."""
    indices = {case: i for i, case in enumerate(cases)}
    people = {name: i for i, name in enumerate(sorted(set(groups.values())))}
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        with gzip.open(stream, "wt", encoding="utf-8", compresslevel=1) as out:
            for result in results:
                row = asdict(result)
                row["case"] = indices[result.case]
                for key in ("score", "base_score"):
                    if row[key] is not None:
                        row[key]["patient_id"] = people[row[key]["patient_id"]]
                out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _short_identity(args, settings):
    """Bind a first pass to an immutable checkpoint and roster, ignoring worker scratch paths."""
    roster = json.loads(args.manifest.read_bytes())
    del roster["root"]
    metadata = _dcp_metadata(args.checkpoint)
    shards = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(metadata.parent.glob("*.distcp"))]
    digest = hashlib.sha256(json.dumps([
        roster, str(metadata.parent.resolve()), shards, asdict(settings), SAMPLING_STEPS,
        args.split, args.use_labels, args.ring_px, args.max_direction_cosine,
    ], sort_keys=True).encode())
    for path in (metadata, args.sft_toml, args.cases, args.donor_cases or args.cases):
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _reuse_first_seed(args, cases, groups, identity):
    from examples.umift.clinical_us.benchmark import BenchmarkResult
    from examples.umift.clinical_us.evaluation import WindowScores

    report_path, scores = args.reuse_first_seed
    report = json.loads(report_path.read_bytes())
    if (args.split != "dev" or len(args.seeds) != 3 or report.get("noise_seeds") != args.seeds[:1]
            or report.get("short_identity") != identity or not report.get("execution_complete")):
        raise ValueError("First-pass scores require the same development checkpoint, protocol and first seed.")
    with scores.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != report.get("scores_sha256"):
            raise ValueError("First-pass score digest mismatch.")
    people = sorted(set(groups.values()))
    results = []
    with gzip.open(scores, "rt", encoding="utf-8") as stream:
        for case_index, (case, line) in enumerate(zip(cases, stream, strict=True)):
            row = json.loads(line)
            patient = groups[case.take_id]
            if (row["case"] != case_index or row["seed"] != args.seeds[0] or row["base_score"] is not None
                    or row["score"]["patient_id"] != people.index(patient)
                    or len(row["score"]["frames"]) != fd.FUTURE_FRAMES):
                raise ValueError("First-pass case, patient or seed does not match the screening run.")
            row["case"] = case
            row["score"]["patient_id"] = patient
            row["score"] = WindowScores(**row["score"])
            results.append(BenchmarkResult(**row))
    return results


def benchmark(args, settings: Settings) -> dict:
    from examples.umift.clinical_us import benchmark as suite

    _validate_seeds(args.seeds)
    if suite.SAMPLING_STEPS != SAMPLING_STEPS:
        raise RuntimeError("Benchmark and runtime disagree on the locked sampling step count.")
    if (
        args.ring_px <= 0 or not -1 <= args.max_direction_cosine < 1
        or args.bootstrap_draws <= 0 or args.bootstrap_seed < 0 or not 0 < args.confidence < 1
    ):
        raise ValueError("Check the explicit mismatch, ROI and bootstrap settings.")
    if args.mode == "long" and (not np.isfinite(args.pad_dt_s) or args.pad_dt_s <= 0):
        raise ValueError("Set a positive interval for synthetic padding at the final block.")
    source, windows, groups = _get_manifest(args.manifest, args.split)
    if args.score_file is not None:
        _output_directory(args.score_file.parent)
        if args.score_file.exists():
            raise FileExistsError("Specify an unused score file before running inference.")
    approved = set(windows)
    cases = _cases(args.cases, args.mode, args.split, approved, groups)
    donors = cases if args.donor_cases is None else _cases(args.donor_cases, args.mode, args.split, approved, groups)
    common = {"groups": groups, "split": args.split}
    results = []
    if args.mode == "short":
        identity = _short_identity(args, settings)
        if args.reuse_first_seed:
            results = _reuse_first_seed(args, cases, groups, identity)
        pool = suite.build_short_pool(source, donors, **common)
        run = partial(suite.evaluate_short, source, use_labels=args.use_labels)
    else:
        pool = suite.build_long_pool(source, donors, **common)
        run = partial(suite.evaluate_long, source, pad_dt_s=args.pad_dt_s)
    run = partial(
        run, **common, donor_pool=pool, seeds=args.seeds[1:] if results else args.seeds,
        ring_px=args.ring_px, max_direction_cosine=args.max_direction_cosine,
    )
    with _reference_predictions(args, settings, run, cases) as reference:
        with _loaded_predictor(args.sft_toml, args.checkpoint, settings) as (predict, evidence):
            with _review(args, cases) as video_sink:
                results.extend(run(cases, predictor=predict, base_predictor=reference, video_sink=video_sink))
            del predict
    if len(results) != len(cases) * len(args.seeds):
        raise RuntimeError("Benchmark did not return the expected case/seed pairs.")
    summary = suite.summarize_benchmark(
        results, bootstrap_draws=args.bootstrap_draws, seed=args.bootstrap_seed, confidence=args.confidence,
    )
    if args.mode == "short":
        summary["short_identity"] = identity
        summary["reused_seeds"] = args.seeds[:1] if args.reuse_first_seed else []
    summary["reference_seeds"] = sorted({r.seed for r in results if r.base_score is not None})
    if args.score_file is not None and _rank() == 0:
        summary["scores_sha256"] = _write_scores(args.score_file, results, cases, groups)
    missing_pairs = sum(result.mismatch is None for result in results)
    baseline_failures = sum(result.base_score is not None and bool(result.base_score.failures) for result in results)
    return {
        **summary, "split": args.split, "mode": args.mode, "sampler": "UniPC", "steps": SAMPLING_STEPS,
        "noise_seeds": args.seeds, "donor_cases": len(donors), "missing_mismatch_runs": missing_pairs,
        "baseline_failures": baseline_failures, "checkpoint_evidence": evidence,
        "settings": asdict(settings),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "donor_cases_sha256": hashlib.sha256((args.donor_cases or args.cases).read_bytes()).hexdigest(),
        "checkpoint_metadata_sha256": hashlib.sha256(_dcp_metadata(args.checkpoint).read_bytes()).hexdigest(),
        "complete": summary["failed_windows"] == 0 and baseline_failures == 0,
        "execution_complete": baseline_failures == 0 and all(
            not result.score.failures or (
                result.mismatch is None and result.score.failures == {"mismatch": "no_eligible_mismatch"}
            )
            for result in results
        ),
    }


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--manifest", required=True, type=Path, help="Anonymous, unpacked FD manifest JSON.")
    parser.add_argument("--sft-toml", required=True, type=Path, help="FD recipe used to build the model graph.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Local model DCP or iteration directory.")
    parser.add_argument("--base-checkpoint", required=True, type=Path, help="Local initialization DCP for recipe resolution.")
    parser.add_argument("--vae", required=True, type=Path, help="Local approved Wan VAE.")
    parser.add_argument("--edge-hf-snapshot", required=True, type=Path, help="Local approved Edge snapshot.")
    parser.add_argument("--fps", required=True, type=float, help="Nominal FPS in the recipe.")
    parser.add_argument("--domain-id", required=True, type=int)
    parser.add_argument("--pad-multiple", required=True, type=int)
    parser.add_argument("--resize-long-edge", type=int, help="Omit to keep native resolution.")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    probe_parser = modes.add_parser("probe", help="Run same-noise trained action/reload checks on one designated training window.")
    _common(probe_parser)
    probe_parser.add_argument("--window-index", type=int, required=True, help="Zero-based position in the approved training list.")
    probe_parser.add_argument("--seed", required=True, type=int)
    probe_parser.add_argument("--reload-atol-8bit", required=True, type=float)
    probe_parser.add_argument("--min-action-mae-8bit", required=True, type=float)
    for mode in ("short", "long"):
        evaluation = modes.add_parser(mode, help=f"Run the explicit {mode}-window benchmark.")
        _common(evaluation)
        evaluation.add_argument("--split", required=True, choices=("dev", "blind"))
        evaluation.add_argument("--cases", required=True, type=Path)
        evaluation.add_argument("--donor-cases", type=Path)
        evaluation.add_argument("--score-file", type=Path, help="New private gzip JSONL of anonymous per-frame scores.")
        evaluation.add_argument("--seeds", required=True, type=int, nargs="+")
        evaluation.add_argument("--ring-px", required=True, type=int)
        evaluation.add_argument("--max-direction-cosine", required=True, type=float)
        evaluation.add_argument("--bootstrap-draws", required=True, type=int)
        evaluation.add_argument("--bootstrap-seed", required=True, type=int)
        evaluation.add_argument("--confidence", required=True, type=float)
        evaluation.add_argument("--reference-checkpoint", type=Path, help="Optional zero-step comparison checkpoint.")
        evaluation.add_argument("--base-cache-root", type=Path, help="Authorized private root for temporary base predictions.")
        evaluation.add_argument("--review-dir", type=Path, help="Explicitly authorized private directory for anonymous MP4s.")
        evaluation.add_argument("--review-case-index", type=int, action="append")
        if mode == "short":
            evaluation.add_argument("--use-labels", action="store_true")
            evaluation.add_argument(
                "--reuse-first-seed", type=Path, nargs=2, metavar=("REPORT", "SCORES"),
                help="Reuse a matching single-seed dev screening run without a reference model.",
            )
        else:
            evaluation.add_argument("--pad-dt-s", required=True, type=float)
    return parser


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    settings = _settings(args)
    _dcp_metadata(args.checkpoint)
    _dcp_metadata(args.base_checkpoint)
    if not args.vae.is_file() or not args.sft_toml.is_file() or not args.edge_hf_snapshot.is_dir():
        parser.error("Local VAE, SFT TOML and Edge snapshot are required.")
    _set_local_model_env(args, settings)
    with redirect_stdout(sys.stderr):
        from cosmos_framework.inference.common.init import init_script

        # Bind LOCAL_RANK and initialize the process group before materializing sharded weights.
        init_script()
        if args.mode == "probe":
            report = probe(args, settings)
            passed = report["action_response_passed"] and report["reload_passed"]
        else:
            report = benchmark(args, settings)
            passed = report["execution_complete"]
    if _rank() == 0:
        print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
