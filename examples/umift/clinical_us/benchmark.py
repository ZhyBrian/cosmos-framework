# SPDX-License-Identifier: OpenMDW-1.1

"""Paired US-1 evaluation with private, blockwise review callbacks.

Build one ordered donor pool from the locked evaluation roster. Pass that same
pool to every shard and merge results before patient bootstrap. Predictors
implement the 30-step protocol; this module supplies identical seeds to every
paired predictor call and does not initialize a model or write clinical files.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from examples.umift.clinical_us import evaluation as metrics
from examples.umift.clinical_us.data import FUTURE_FRAMES, HISTORY_FRAMES, ClinicalUSData, WindowRef
from examples.umift.clinical_us.rollout import (
    MismatchMatch,
    MotionTrajectory,
    choose_mismatch,
    rollout_start,
    static_actions,
)

SAMPLING_STEPS = 30
Predictor = Callable[[np.ndarray, np.ndarray, int], np.ndarray]
_PANELS = ("copy", "base_correct", "correct", "static", "mismatch", "target")
_ERRORS = ("mae_8bit", "local_rms_mae_8bit", "gradient_magnitude_mae_8bit", "temporal_residual_8bit_s")


@dataclass(frozen=True)
class LongCase:
    take_id: str
    segment_start: int
    percent: int


@dataclass(frozen=True, repr=False)
class VideoBlock:
    """Transient input to a caller-owned video encoder or private review sink."""

    case: WindowRef | LongCase
    seed: int
    index: int
    frame_indices: np.ndarray
    elapsed_s: np.ndarray
    panels: dict[str, np.ndarray | None]


@dataclass(frozen=True, repr=False)
class BenchmarkResult:
    case: WindowRef | LongCase
    seed: int
    score: metrics.WindowScores
    base_score: metrics.WindowScores | None
    coverage: dict
    mismatch: dict | None
    donor_pool_signature: str


def _patient(groups: Mapping[str, str], take_id: str) -> str:
    patient = groups.get(take_id)
    if not isinstance(patient, str) or not patient:
        raise ValueError("Every selected take needs an anonymous patient group.")
    return patient


def _seeds(seeds: Iterable[int]) -> tuple[int, ...]:
    result = tuple(seeds)
    if (
        not result
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in result)
        or len(set(result)) != len(result)
    ):
        raise ValueError("Use explicit unique unsigned 32-bit evaluation seeds.")
    return result


def _validate_protocol(split: str, ring_px: int, max_direction_cosine: float) -> None:
    if not isinstance(split, str) or not split:
        raise ValueError("Provide the locked evaluation split.")
    if type(ring_px) is not int or ring_px <= 0:
        raise ValueError("Provide a positive ROI ring width in native pixels.")
    if not np.isfinite(max_direction_cosine) or not -1 <= max_direction_cosine < 1:
        raise ValueError("Provide the locked mismatch cosine threshold in [-1, 1).")


def _block_seed(seed: int, index: int) -> int:
    if index == 0:
        return seed
    return int(np.random.SeedSequence([seed, index]).generate_state(1)[0])


def _predict(
    predictor: Predictor, history: np.ndarray, actions: np.ndarray, seed: int
) -> tuple[np.ndarray | None, str | None]:
    try:
        output = np.asarray(predictor(history.copy(), actions.copy(), seed))
    except (RuntimeError, TypeError, ValueError):
        return None, "predictor_error"
    if output.shape != (FUTURE_FRAMES, *history.shape[1:]) or output.dtype != np.uint8:
        return None, "invalid_generated_video"
    return output.copy(), None


def _pool_signature(donor_pool: Sequence[MotionTrajectory]) -> str:
    digest = hashlib.sha256()
    for motion in donor_pool:
        actions = np.asarray(motion.physical_actions, dtype="<f8", order="C")
        intervals = np.asarray(motion.action_dt_s, dtype="<f8", order="C")
        identity = (motion.subject_id, motion.split, actions.shape, intervals.shape)
        digest.update(json.dumps(identity, separators=(",", ":")).encode())
        digest.update(actions.tobytes())
        digest.update(intervals.tobytes())
    return digest.hexdigest()


def _mismatch_provenance(match: MismatchMatch | None) -> dict | None:
    if match is None:
        return None
    return {
        "donor_index": match.candidate_index,
        "speed_error_m_s": match.speed_error_m_s,
        "direction_cosine": match.direction_cosine,
    }


def build_short_pool(
    source: ClinicalUSData,
    windows: Iterable[WindowRef],
    *,
    groups: Mapping[str, str],
    split: str,
) -> tuple[MotionTrajectory, ...]:
    """Build the fixed short-window control pool from explicit approved windows."""
    pool = []
    seen = set()
    for ref in windows:
        if ref in seen:
            raise ValueError("The short-window donor roster contains duplicate windows.")
        seen.add(ref)
        patient = _patient(groups, ref.take_id)
        physical, dt = source.read_recorded_trajectory(ref)
        pool.append(MotionTrajectory(patient, split, physical, dt))
    return tuple(pool)


def _long_motion(source, case, groups, split):
    patient = _patient(groups, case.take_id)
    segment = next((s for s in source.iter_segments(case.take_id) if s.first == case.segment_start), None)
    if segment is None:
        raise ValueError("The requested start is not a legal contiguous segment boundary.")
    current = rollout_start(segment, case.percent)
    offset = current - segment.first
    elapsed = segment.elapsed_s[offset:] - segment.elapsed_s[offset]
    motion = MotionTrajectory(patient, split, segment.physical_actions[offset:], np.diff(elapsed))
    return segment, current, elapsed, motion


def build_long_pool(
    source: ClinicalUSData,
    cases: Iterable[LongCase],
    *,
    groups: Mapping[str, str],
    split: str,
) -> tuple[MotionTrajectory, ...]:
    """Build a preapproved suffix pool. Longer donors may be truncated at replay."""
    pool = []
    seen = set()
    for case in cases:
        if case in seen:
            raise ValueError("The long donor roster contains duplicate cases.")
        seen.add(case)
        _, _, _, motion = _long_motion(source, case, groups, split)
        pool.append(motion)
    return tuple(pool)


def _score_base(patient, source, elapsed, prediction, failure, ring_px, nodule, nipple):
    score = metrics.score_window(
        patient_id=patient, target=source.future, correct=prediction, static=None, mismatch=None, copy=None,
        elapsed_s=elapsed, ring_px=ring_px, current=source.history[-1], nodule=nodule, nipple=nipple,
    )
    return metrics.WindowScores(patient, score.frames, {"correct": failure} if failure else {})


def evaluate_short(
    source: ClinicalUSData,
    windows: Iterable[WindowRef],
    *,
    groups: Mapping[str, str],
    split: str,
    donor_pool: Sequence[MotionTrajectory],
    predictor: Predictor,
    seeds: Iterable[int],
    ring_px: int,
    max_direction_cosine: float,
    base_predictor: Predictor | None = None,
    use_labels: bool = False,
    base_only: bool = False,
    video_sink: Callable[[VideoBlock], None] | None = None,
) -> Iterable[BenchmarkResult]:
    """Evaluate the fixed-history six panels one window/seed at a time.

    In base_only mode, predictor supplies the baseline and is called only with
    correct actions. It can populate a private cache for serialized model loads.
    """
    _validate_protocol(split, ring_px, max_direction_cosine)
    seeds = _seeds(seeds)
    if base_only:
        if base_predictor is not None:
            raise ValueError("For base_only, pass the baseline through predictor.")
        base_predictor = predictor
    signature = _pool_signature(donor_pool)
    seen = set()
    for ref in windows:
        if ref in seen:
            raise ValueError("The short evaluation roster contains duplicate windows.")
        seen.add(ref)
        patient = _patient(groups, ref.take_id)
        sample = source.read_training(ref)
        reference = MotionTrajectory(patient, split, sample.physical_actions, sample.action_dt_s)
        match = None if base_only else choose_mismatch(reference, donor_pool, max_direction_cosine=max_direction_cosine)
        elapsed = np.cumsum(sample.action_dt_s)
        labels = source.read_labels(ref) if use_labels else None
        nodule = None if labels is None else labels.nodule[HISTORY_FRAMES:]
        nipple = None if labels is None else labels.nipple[HISTORY_FRAMES:]
        current = sample.history[-1]
        copy = np.broadcast_to(current, sample.future.shape)
        controls = {} if base_only else {
            "correct": sample.actions, "static": source.normalize_actions(static_actions(FUTURE_FRAMES)),
        }
        if match is not None:
            controls["mismatch"] = source.normalize_actions(match.trajectory.physical_actions)
        for seed in seeds:
            panels = dict.fromkeys(_PANELS)
            panels.update(copy=copy, target=sample.future)
            failures = {} if match is not None or base_only else {"mismatch": "no_eligible_mismatch"}
            for name, actions in controls.items():
                panels[name], failure = _predict(predictor, sample.history, actions, seed)
                if failure:
                    failures[name] = failure
            base_score = None
            if base_predictor is not None:
                panels["base_correct"], failure = _predict(base_predictor, sample.history, sample.actions, seed)
                base_score = _score_base(
                    patient, sample, elapsed, panels["base_correct"], failure, ring_px, nodule, nipple,
                )
            score = metrics.score_window(
                patient_id=patient, target=sample.future, correct=panels["correct"], static=panels["static"],
                mismatch=panels["mismatch"], copy=copy, elapsed_s=elapsed, nodule=nodule, nipple=nipple,
                ring_px=ring_px, current=current,
            )
            score = metrics.WindowScores(patient, score.frames, {} if base_only else {**score.failures, **failures})
            names = (*metrics.VARIANTS, "base_correct") if base_predictor is not None else metrics.VARIANTS
            covered = {name: FUTURE_FRAMES if panels[name] is not None else 0 for name in names}
            coverage = _coverage(FUTURE_FRAMES, elapsed, covered)
            if video_sink is not None:
                start = ref.start + HISTORY_FRAMES
                video_sink(VideoBlock(ref, seed, 0, np.arange(start, start + FUTURE_FRAMES), elapsed, panels))
            yield BenchmarkResult(ref, seed, score, base_score, coverage, _mismatch_provenance(match), signature)


def _truth(source, take_id, start, length):
    """Read at most one block via the reader's bounded native-image API."""
    pieces = []
    for offset in range(0, length, HISTORY_FRAMES):
        n = min(length - offset, HISTORY_FRAMES)
        pixels, _ = source.read_history(WindowRef(take_id, start + offset), n)
        pieces.append(pixels)
    return np.concatenate(pieces)


def _long_donors(pool, length):
    for motion in pool:
        # Preserve original candidate indices across shards and lengths.
        yield MotionTrajectory(
            motion.subject_id, motion.split, motion.physical_actions[:length], motion.action_dt_s[:length],
        )


def _coverage(expected, elapsed, covered, *, initial_padding=0, take_count=None, display_current=False):
    tail = expected % FUTURE_FRAMES
    branches = {}
    for name, count in covered.items():
        branches[name] = {
            "covered_targets": count,
            "full_block_targets": min(expected - tail, count),
            "tail_targets": max(0, count - (expected - tail)),
            "forecast_coverage": count / expected if expected else None,
            "covered_seconds": float(elapsed[count - 1]) if count else 0.0,
        }
        if take_count is not None:
            branches[name]["take_coverage"] = (count + int(display_current)) / take_count
    return {
        "expected_targets": expected, "planned_seconds": float(elapsed[-1]) if expected else 0.0,
        "expected_tail_targets": tail, "initial_padding": initial_padding, "branches": branches,
    }


def _long_score(elapsed, previous_time, target, panels, previous_target, previous_predictions, offset, is_tail):
    """Share first-difference state across block boundaries at actual timestamps."""
    region = {"whole_image": np.ones(target.shape[1:], dtype=bool)}
    for j, time in enumerate(elapsed):
        dt = time - previous_time
        observed = {}
        actual = target[j].astype(np.float32)
        for name, values in panels.items():
            if values is None:
                continue
            prediction = values[j].astype(np.float32)
            temporal = previous_target, previous_predictions[name], region, dt
            observed[name] = metrics._frame_metrics(actual, prediction, region, temporal)
            previous_predictions[name] = prediction
        yield {
            "frame": offset + j + 1, "elapsed_s": float(time), "dt_s": float(dt),
            "is_tail": is_tail, "branches": observed,
        }
        previous_time, previous_target = time, actual


def _evaluate_long_seed(
    source, case, segment, current, elapsed, reference, match, real, *, seed, predictor, base_predictor,
    pad_dt_s, video_sink, signature, base_only,
):
    expected = len(reference.action_dt_s)
    padding = HISTORY_FRAMES - len(real)
    initial = np.concatenate((np.repeat(real[:1], padding, axis=0), real))
    anchor = initial[-1].copy()
    correct = reference.physical_actions
    physical = {} if base_only else {"correct": correct, "static": static_actions(expected)}
    if match is not None:
        physical["mismatch"] = match.trajectory.physical_actions
    if base_predictor is not None:
        physical["base_correct"] = correct
    history = dict.fromkeys(physical, initial)
    failures = {} if match is not None or not expected or base_only else {"mismatch": "no_eligible_mismatch"}
    names = (*metrics.VARIANTS, "base_correct") if base_predictor is not None else metrics.VARIANTS
    covered = dict.fromkeys(names, 0)
    previous_predictions = dict.fromkeys(names, anchor.astype(np.float32))
    frames, base_frames = [], []
    previous_target = anchor.astype(np.float32)
    for index, offset in enumerate(range(0, expected, FUTURE_FRAMES)):
        n = min(FUTURE_FRAMES, expected - offset)
        missing = FUTURE_FRAMES - n
        seed_now = _block_seed(seed, index)
        panels = dict.fromkeys(_PANELS)
        for name in tuple(history):
            planned = np.concatenate((physical[name][offset : offset + n], static_actions(missing)))
            model = base_predictor if name == "base_correct" else predictor
            prediction, failure = _predict(model, history[name], source.normalize_actions(planned), seed_now)
            if failure is not None:
                failures[name] = failure
                history.pop(name)
                continue
            if not missing:
                history[name] = prediction[-HISTORY_FRAMES:].copy()
            panels[name] = prediction[:n]
            covered[name] += n

        target = _truth(source, case.take_id, current + offset + 1, n)
        panels["copy"] = np.broadcast_to(anchor, target.shape)
        panels["target"] = target
        covered["copy"] += n
        scoring = {name: panels[name] for name in names}
        times = elapsed[offset + 1 : offset + n + 1]
        rows = _long_score(
            times, elapsed[offset], target, scoring, previous_target, previous_predictions, offset, bool(missing),
        )
        for phase, row in enumerate(rows):
            translation = correct[offset + phase, :3]
            row.update({
                "native_frame": current + row["frame"], "block": index, "phase": phase,
                "reference_local_translation_m": translation.tolist(),
                "reference_speed_m_s": float(np.linalg.norm(translation) / row["dt_s"]),
            })
            baseline = row["branches"].pop("base_correct", None)
            if baseline is not None:
                base_frames.append({**row, "branches": {"correct": baseline}})
            frames.append(row)
        previous_target = target[-1].astype(np.float32)
        if video_sink is not None:
            frame_indices = np.arange(current + offset + 1, current + offset + n + 1)
            if index == 0:
                frame_indices = np.r_[current, frame_indices]
                video_panels = {
                    name: np.concatenate((anchor[None], values)) if values is not None else None
                    for name, values in panels.items()
                }
                times = np.r_[0.0, times]
            else:
                video_panels = panels
            video_sink(VideoBlock(case, seed, index, frame_indices, times, video_panels))
    if expected == 0 and video_sink is not None:
        panels = {name: anchor[None] if name in ("copy", "target") or name in physical else None for name in _PANELS}
        video_sink(VideoBlock(case, seed, 0, np.array([current]), np.array([0.0]), panels))

    baseline_failure = failures.pop("base_correct", None)
    base_score = None
    if base_predictor is not None:
        base_score = metrics.WindowScores(
            reference.subject_id, base_frames, {"correct": baseline_failure} if baseline_failure is not None else {},
        )
    score = metrics.WindowScores(reference.subject_id, frames, failures)
    coverage = _coverage(
        expected, elapsed[1:], covered, initial_padding=padding, take_count=segment.take_count, display_current=True,
    )
    coverage.update({
        "pad_dt_s": float(pad_dt_s), "segment_start": segment.first, "segment_stop": segment.stop,
        "current_frame": current, "current_elapsed_in_segment_s": float(segment.elapsed_s[current - segment.first]),
    })
    return BenchmarkResult(case, seed, score, base_score, coverage, _mismatch_provenance(match), signature)


def evaluate_long(
    source: ClinicalUSData,
    cases: Iterable[LongCase],
    *,
    groups: Mapping[str, str],
    split: str,
    donor_pool: Sequence[MotionTrajectory],
    predictor: Predictor,
    seeds: Iterable[int],
    ring_px: int,
    max_direction_cosine: float,
    pad_dt_s: float,
    base_predictor: Predictor | None = None,
    base_only: bool = False,
    video_sink: Callable[[VideoBlock], None] | None = None,
) -> Iterable[BenchmarkResult]:
    """Score the real suffix blockwise while each branch feeds back its own pixels.

    Long scores cover the full image. The optional video sink receives each
    aligned block synchronously; retaining every block is the sink's choice.
    Synthetic tail steps affect model input only, and are excluded from scoring
    and video. In base_only mode, predictor serves only the baseline branch.
    The predictor uses nominal model timing rather than per-step dt;
    the virtual interval is still validated as part of the caller's protocol.
    """
    _validate_protocol(split, ring_px, max_direction_cosine)
    seeds = _seeds(seeds)
    if not np.isfinite(pad_dt_s) or pad_dt_s <= 0:
        raise ValueError("Provide a positive synthetic tail interval in seconds.")
    if base_only:
        if base_predictor is not None:
            raise ValueError("For base_only, pass the baseline through predictor.")
        base_predictor = predictor
    signature = _pool_signature(donor_pool)
    seen = set()
    for case in cases:
        if case in seen:
            raise ValueError("The long evaluation roster contains duplicate cases.")
        seen.add(case)
        segment, current, elapsed, reference = _long_motion(source, case, groups, split)
        match = None
        if not base_only:
            donors = _long_donors(donor_pool, len(reference.action_dt_s))
            match = choose_mismatch(reference, donors, max_direction_cosine=max_direction_cosine)
        first = max(segment.first, current - HISTORY_FRAMES + 1)
        real, _ = source.read_history(WindowRef(case.take_id, first), current - first + 1)
        for seed in seeds:
            yield _evaluate_long_seed(
                source, case, segment, current, elapsed, reference, match, real, seed=seed, predictor=predictor,
                base_predictor=base_predictor, pad_dt_s=pad_dt_s, video_sink=video_sink, signature=signature,
                base_only=base_only,
            )


def _matched_effects(results):
    """Pair common frames first, then average seeds, cases and patients."""
    gains = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    counts = defaultdict(lambda: {"paired_frames": 0, "paired_seed_runs": 0})
    for result in results:
        by_run = defaultdict(list)
        base_by_frame = {}
        if result.base_score is not None:
            base_by_frame = {row["frame"]: row["branches"].get("correct") for row in result.base_score.frames}
        for row in result.score.frames:
            correct = row["branches"].get("correct", {})
            controls = {name: row["branches"].get(name) for name in metrics.CONTROLS}
            if result.base_score is not None:
                controls["base_correct"] = base_by_frame.get(row["frame"])
            for control, branch in controls.items():
                if not branch:
                    continue
                for region in sorted(correct.keys() & branch.keys()):
                    for name in (*_ERRORS, "ssim"):
                        a, b = correct[region].get(name), branch[region].get(name)
                        if a is not None and b is not None:
                            by_run[control, region, name].append(a - b if name == "ssim" else b - a)
        for key, values in by_run.items():
            gains[key][result.score.patient_id][result.case].append(float(np.mean(values)))
            counts[key]["paired_frames"] += len(values)
            counts[key]["paired_seed_runs"] += 1
    return gains, counts


def _pair_summary(results, bootstrap_draws, seed, confidence):
    gains, counts = _matched_effects(results)
    paired = {}
    rng = np.random.default_rng(seed)
    for key, patients in sorted(gains.items()):
        control, region, name = key
        effects = np.sort([np.mean([np.mean(values) for values in runs.values()]) for runs in patients.values()])
        n = len(effects)
        interval = None
        if n >= 2:
            draws = rng.choice(effects, size=(bootstrap_draws, n), replace=True).mean(axis=1)
            alpha = (1 - confidence) / 2
            interval = np.quantile(draws, [alpha, 1 - alpha]).tolist()
        paired.setdefault(control, {}).setdefault(region, {})[name] = {
            "gain": float(np.mean(effects)), "ci": interval,
            "ci_crosses_zero": interval[0] <= 0 <= interval[1] if interval else None,
            "patients": n, "paired_windows": sum(map(len, patients.values())),
            "anonymous_patient_gains": effects.tolist(), **counts[key],
        }
    return paired


def summarize_benchmark(results: Iterable[BenchmarkResult], *, bootstrap_draws: int, seed: int, confidence: float) -> dict:
    """Merge shards and report patient-weighted, same-frame paired improvements."""
    results = sorted(results, key=lambda item: (type(item.case).__name__, repr(item.case), item.seed))
    pool_by_mode = defaultdict(set)
    for result in results:
        pool_by_mode[type(result.case).__name__].add(result.donor_pool_signature)
    if any(len(signatures) > 1 for signatures in pool_by_mode.values()):
        raise ValueError("All shards for an evaluation mode must use the same ordered donor pool.")
    keys = {(result.case, result.seed) for result in results}
    if len(keys) != len(results):
        raise ValueError("A benchmark case/seed pair occurs in multiple shard results.")
    summary = metrics.summarize_patients(
        (result.score for result in results), bootstrap_draws=bootstrap_draws, seed=seed, confidence=confidence,
    )
    summary["seed_evaluations"] = len(results)
    summary["unique_cases"] = len({result.case for result in results})
    summary["paired_metrics"] = paired = _pair_summary(results, bootstrap_draws, seed, confidence)
    summary["paired_correct_vs"] = {}
    for control in metrics.CONTROLS:
        pair = paired.get(control, {}).get("whole_image", {}).get("mae_8bit")
        summary["paired_correct_vs"][control] = {
            "gain_8bit": pair["gain"] if pair else None, "ci_8bit": pair["ci"] if pair else None,
            "ci_crosses_zero": pair["ci_crosses_zero"] if pair else None,
            "patients": pair["patients"] if pair else 0, "paired_windows": pair["paired_windows"] if pair else 0,
            "paired_frames": pair["paired_frames"] if pair else 0,
            "paired_seed_runs": pair["paired_seed_runs"] if pair else 0,
            "anonymous_patient_gains_8bit": pair["anonymous_patient_gains"] if pair else [],
        }
    expected = sum(result.coverage["expected_targets"] for result in results)
    summary["coverage"] = {"expected_targets": expected, "branches": {}}
    for branch in sorted({name for result in results for name in result.coverage["branches"]}):
        eligible = [result.coverage for result in results if branch in result.coverage["branches"]]
        planned = sum(coverage["expected_targets"] for coverage in eligible)
        fields = ("covered_targets", "full_block_targets", "tail_targets")
        branch_coverage = {field: sum(coverage["branches"][branch][field] for coverage in eligible) for field in fields}
        branch_coverage["forecast_coverage"] = branch_coverage["covered_targets"] / planned if planned else None
        summary["coverage"]["branches"][branch] = branch_coverage
    base_scores = [result.base_score for result in results if result.base_score is not None]
    if base_scores:
        summary["base_correct"] = metrics.summarize_patients(
            base_scores, bootstrap_draws=bootstrap_draws, seed=seed, confidence=confidence,
        )
    long = [result for result in results if isinstance(result.case, LongCase)]
    if long:
        summary["long_block_metrics"] = {}
        for label, is_tail in (("full", False), ("tail", True)):
            subset = []
            for result in long:
                selected = [row for row in result.score.frames if row["is_tail"] == is_tail]
                if not selected:
                    continue
                base = result.base_score
                if base is not None:
                    base = replace(base, frames=[row for row in base.frames if row["is_tail"] == is_tail])
                subset.append(replace(result, score=replace(result.score, frames=selected), base_score=base))
            if subset:
                region_summary = metrics.summarize_patients(
                    (item.score for item in subset), bootstrap_draws=bootstrap_draws, seed=seed, confidence=confidence,
                )
                summary["long_block_metrics"][label] = {
                    "metrics": region_summary["metrics"], "seed_evaluations": len(subset),
                    "paired_metrics": _pair_summary(subset, bootstrap_draws, seed, confidence),
                }
    return summary
