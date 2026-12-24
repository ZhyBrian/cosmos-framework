# SPDX-License-Identifier: OpenMDW-1.1
"""Select a fixed anonymous US-1 review roster from locally approved metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from examples.umift.clinical_us.benchmark import LongCase, build_long_pool, build_short_pool
from examples.umift.clinical_us.data import (
    FUTURE_FRAMES,
    HISTORY_FRAMES,
    WINDOW_FRAMES,
    ClinicalUSData,
    TakeSelection,
    WindowRef,
)
from examples.umift.clinical_us.rollout import MotionTrajectory, choose_mismatch, rollout_start

WINDOWS_PER_PERSON = 8
LONG_STARTS = (0, 33, 67)
MAX_DIRECTION_COSINE = 0.0
TIME_BANDS = ("early", "middle", "late")
SPEED_BANDS = ("slow", "median", "fast")
EVENT_BANDS = ("neither", "nodule_only", "nipple_only", "both")


@dataclass(frozen=True)
class _Candidate:
    ref: WindowRef
    time_band: str
    speed_m_s: float
    event_band: str
    simultaneous: bool


def _private_mapping(root: Path, mapping_path: Path, split: str) -> tuple[list[dict], list[dict]]:
    try:
        index_bytes = (root / "index" / "sequences.jsonl").read_bytes()
        mapping = json.loads(mapping_path.read_bytes())
        if hashlib.sha256(index_bytes).hexdigest() != mapping["index_sha256"]:
            raise ValueError("The normal index no longer matches the private mapping.")
        selected = mapping["splits"][split]
        rows = [json.loads(line) for line in index_bytes.splitlines()]
    except (OSError, KeyError, TypeError):
        raise ValueError("Cannot read the approved mapping or normal index.") from None
    if not selected:
        raise ValueError("The approved split has no assigned takes.")
    return selected, rows


def _metadata(root: Path, row: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read only timestamp and reviewed event presence. Never open pixel payloads."""
    try:
        path = (root / row["frames_npz"]).resolve()
        samples = root / "samples"
        if not path.is_relative_to(samples) or path.suffix != ".npz":
            raise ValueError("Approved metadata must be inside the normal samples tree.")
        with np.load(path, allow_pickle=False) as arrays:
            times = arrays["timestamp_s"]
            nodule_valid = arrays["nodule_label_valid"]
            nipple_valid = arrays["nipple_label_valid"]
            nodule = arrays["nodule_present"]
            nipple = arrays["nipple_present"]
    except (OSError, KeyError, TypeError):
        raise ValueError("Cannot read approved take event and timing metadata.") from None
    expected = (row["frames"],)
    if (
        any(value.shape != expected for value in (times, nodule_valid, nipple_valid, nodule, nipple))
        or not np.isfinite(times).all()
        or nodule_valid.dtype != np.bool_
        or nipple_valid.dtype != np.bool_
        or not nodule_valid.all()
        or not nipple_valid.all()
        or not np.isin(nodule, (0, 1)).all()
        or not np.isin(nipple, (0, 1)).all()
    ):
        raise ValueError("Approved timing or audited event fields are invalid.")
    return times, nodule.astype(bool), nipple.astype(bool)


def _take_candidates(segment, take_times, nodule, nipple):
    n = segment.stop - segment.first
    count = n - WINDOW_FRAMES + 1
    if count <= 0:
        return
    current = np.arange(count) + HISTORY_FRAMES - 1
    end = current + FUTURE_FRAMES
    native_current = segment.first + current
    duration = take_times[-1] - take_times[0]
    if duration <= 0:
        raise ValueError("A selected take has no positive acquisition time span.")
    relative = (take_times[native_current] - take_times[0]) / duration
    bins = np.clip(np.floor(relative * len(TIME_BANDS)).astype(int), 0, len(TIME_BANDS) - 1)
    distance = np.r_[0, np.cumsum(np.linalg.norm(segment.physical_actions[:, :3], axis=-1))]
    speeds = (distance[end] - distance[current]) / (segment.elapsed_s[end] - segment.elapsed_s[current])
    for i, (native, time_bin, speed) in enumerate(zip(native_current, bins, speeds, strict=True)):
        future = slice(native + 1, native + 1 + FUTURE_FRAMES)
        has_nodule = nodule[future].any()
        has_nipple = nipple[future].any()
        event = EVENT_BANDS[int(has_nodule) + 2 * int(has_nipple)]
        simultaneous = bool(np.any(nodule[future] & nipple[future]))
        yield _Candidate(
            WindowRef(segment.take_id, segment.first + i), TIME_BANDS[time_bin], float(speed), event, simultaneous,
        )


def _strata(candidates: list[_Candidate]) -> tuple[list[tuple[str, str, str]], float | None]:
    if not candidates:
        return [], None
    median = float(np.median([item.speed_m_s for item in candidates]))
    bands = []
    for item in candidates:
        if np.isclose(item.speed_m_s, median, rtol=1e-12, atol=1e-12):
            speed_band = "median"
        else:
            speed_band = "slow" if item.speed_m_s < median else "fast"
        bands.append((item.time_band, speed_band, item.event_band))
    return bands, median


def _overlap(item: _Candidate, selected: list[_Candidate]) -> tuple[int, int, int]:
    distances = [
        abs(item.ref.start - other.ref.start) for other in selected if other.ref.take_id == item.ref.take_id
    ]
    if not distances:
        return 1, 0, 0
    overlap = sum(max(0, WINDOW_FRAMES - distance) for distance in distances)
    return 0, overlap, min(distances)


def _select(candidates: list[_Candidate], tags: list[tuple[str, str, str]]) -> list[int]:
    """Prioritize newly represented strata, then disjoint and separated windows."""
    covered = Counter()
    chosen = []
    selected = []
    used = set()
    for _ in range(min(WINDOWS_PER_PERSON, len(candidates))):
        needs_cooccurrence = not any(item.simultaneous for item in selected)

        def priority(i: int):
            new = sum(covered[tag] == 0 for tag in tags[i] if tag != "median")
            new += int(needs_cooccurrence and candidates[i].simultaneous)
            new_take, overlap, separation = _overlap(candidates[i], selected)
            return new, -overlap, new_take, separation, -sum(covered[tag] for tag in tags[i])

        index = max((i for i in range(len(candidates)) if i not in used), key=priority)
        chosen.append(index)
        selected.append(candidates[index])
        used.add(index)
        covered.update(tags[index])
    return chosen


def _counts(rows: list[tuple[str, str, str]]) -> dict:
    counters = tuple(Counter() for _ in range(3))
    for item in rows:
        for counter, tag in zip(counters, item, strict=True):
            counter[tag] += 1
    return {
        key: {band: counts[band] for band in bands}
        for key, bands, counts in zip(
            ("time", "speed", "event"), (TIME_BANDS, SPEED_BANDS, EVENT_BANDS), counters, strict=True
        )
    }


def _mismatch_coverage(pool: tuple[MotionTrajectory, ...], *, trim_long: bool) -> dict:
    matches = 0
    no_target = 0
    speed_errors = []
    direction = []
    for reference in pool:
        length = len(reference.action_dt_s)
        if length == 0:
            no_target += 1
            continue
        donors = pool
        if trim_long:
            donors = (
                MotionTrajectory(item.subject_id, item.split, item.physical_actions[:length], item.action_dt_s[:length])
                for item in pool
            )
        result = choose_mismatch(reference, donors, max_direction_cosine=MAX_DIRECTION_COSINE)
        if result is not None:
            matches += 1
            speed_errors.append(result.speed_error_m_s)
            direction.append(result.direction_cosine)
    targets = len(pool) - no_target
    return {
        "matched": matches, "no_eligible_donor": targets - matches, "no_forecast_targets": no_target,
        "forecast_cases": targets, "coverage": matches / targets if targets else None,
        "median_speed_error_m_s": float(np.median(speed_errors)) if speed_errors else None,
        "max_direction_cosine": max(direction) if direction else None,
    }


def build_cases(root: str | Path, mapping_path: str | Path, *, split: str, max_dt_s: float | None = None) -> dict:
    """Read approved normal-take metadata and produce only anonymous case IDs."""
    if split not in ("dev", "blind"):
        raise ValueError("An explicitly approved development or blind split is required.")
    root = Path(root).resolve()
    entries, rows = _private_mapping(root, Path(mapping_path), split)
    source = ClinicalUSData(
        root, [TakeSelection(item["take_id"], item["normal_index_row"]) for item in entries], max_dt_s=max_dt_s,
    )
    group_ids = {}
    patients = {}
    for item in entries:
        group = item.get("group")
        if not isinstance(group, str) or not group:
            raise ValueError("Every mapped take must have an anonymous patient group.")
        group_ids[item["take_id"]] = group
        patients.setdefault(group, []).append(item)

    windows, long_cases, people, all_selected_tags = [], [], [], []
    for index, takes in enumerate(patients.values()):
        candidates = []
        longest = None
        for take in takes:
            times, nodule, nipple = _metadata(root, rows[take["normal_index_row"]])
            for segment in source.iter_segments(take["take_id"]):
                rank = (float(segment.elapsed_s[-1]), segment.stop - segment.first)
                if longest is None or rank > longest[0]:
                    longest = rank, segment
                candidates.extend(_take_candidates(segment, times, nodule, nipple))

        tags, median = _strata(candidates)
        chosen = _select(candidates, tags)
        windows.extend(candidates[i].ref for i in chosen)
        selected = [tags[i] for i in chosen]
        overlapping = sum(
            candidates[a].ref.take_id == candidates[b].ref.take_id
            and abs(candidates[a].ref.start - candidates[b].ref.start) < WINDOW_FRAMES
            for a, b in combinations(chosen, 2)
        )
        all_selected_tags.extend(selected)
        available_counts, selected_counts = _counts(tags), _counts(selected)
        uncovered = {
            key: [band for band in counts if counts[band] and not selected_counts[key][band]]
            for key, counts in available_counts.items()
        }
        long_segments = 0
        forecastable_starts = 0
        if longest is not None:
            _, segment = longest
            long_cases.extend(LongCase(segment.take_id, segment.first, percent) for percent in LONG_STARTS)
            long_segments = 1
            forecastable_starts = sum(rollout_start(segment, percent) < segment.stop - 1 for percent in LONG_STARTS)

        people.append({
            "roster_person": index, "eligible_short_windows": len(candidates), "selected_short_windows": len(chosen),
            "short_speed_median_m_s": median, "available_strata": available_counts, "selected_strata": selected_counts,
            "available_strata_not_selected": uncovered, "selected_overlapping_pairs": overlapping,
            "available_same_frame_cooccurrence": sum(item.simultaneous for item in candidates),
            "selected_same_frame_cooccurrence": sum(candidates[i].simultaneous for i in chosen),
            "long_segments": long_segments, "forecastable_long_starts": forecastable_starts,
        })

    short_pool = build_short_pool(source, windows, groups=group_ids, split=split)
    long_pool = build_long_pool(source, long_cases, groups=group_ids, split=split)
    return {
        "split": split, "windows": [asdict(ref) for ref in windows], "long_cases": [asdict(case) for case in long_cases],
        "diagnostics": {
            "patients": len(people), "windows_per_patient": WINDOWS_PER_PERSON, "long_start_percentages": list(LONG_STARTS),
            "complete": all(
                item["selected_short_windows"] == WINDOWS_PER_PERSON
                and item["forecastable_long_starts"] == len(LONG_STARTS)
                for item in people
            ),
            "max_dt_s": max_dt_s, "mismatch_direction_cosine_ceiling": MAX_DIRECTION_COSINE,
            "short_selected_strata": _counts(all_selected_tags),
            "short_mismatch": _mismatch_coverage(short_pool, trim_long=False),
            "long_mismatch": _mismatch_coverage(long_pool, trim_long=True),
            "people": people,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "blind"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-dt-s", type=float)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error("Write the anonymous roster outside the clinical data root.")
    result = build_cases(args.root, args.mapping, split=args.split, max_dt_s=args.max_dt_s)
    os.umask(0o077)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    print(json.dumps({
        "split": args.split, "patients": result["diagnostics"]["patients"], "short_windows": len(result["windows"]),
        "long_cases": len(result["long_cases"]), "complete": result["diagnostics"]["complete"],
        "short_mismatch": result["diagnostics"]["short_mismatch"], "long_mismatch": result["diagnostics"]["long_mismatch"],
    }, allow_nan=False, separators=(",", ":")))
    return 0 if result["diagnostics"]["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
