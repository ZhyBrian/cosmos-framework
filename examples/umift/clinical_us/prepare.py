# SPDX-License-Identifier: OpenMDW-1.1
"""Group the native series before sampling. Private row mapping never goes to a worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .data import ActionStats, ClinicalUSData, TakeSelection

SPLITS = ("train", "dev", "blind")


def group_split(features, seed=42):
    """Choose a fixed 57/7/7 permutation, blind to any model output."""
    x = np.asarray(features, dtype=float)
    if len(x) != 71 or not np.isfinite(x).all():
        raise ValueError("Expected 71 confirmed independent groups")
    rng = np.random.default_rng(seed)
    target = x.sum(0) * (7 / 71)
    best = np.inf
    result = None
    for _ in range(120):
        permutations = rng.random((4096, 71)).argsort(axis=1)
        holds = x[permutations[:, :14]].reshape(4096, 2, 7, -1).sum(2)
        loss = ((holds - target) / np.maximum(target, 1)) ** 2
        # Cover all six batches, both events and co-occurrences in each holdout.
        cost = (holds[:, :, :9] == 0).sum((1, 2)) * 100 + loss.sum((1, 2))
        idx = cost.argmin()
        if cost[idx] < best:
            best, order = cost[idx], permutations[idx]
            result = dict(train=order[14:], dev=order[:7], blind=order[7:14])
    return result


def make_groups(root, rows):
    grouped = defaultdict(list)
    dates = sorted({r["date"] for r in rows})
    if len(dates) != 6 or len(rows) != 141 or any(r["excluded"] for r in rows):
        raise ValueError("Unexpected source release")
    for i, row in enumerate(rows):
        grouped[row["sample"]].append(i)
    groups = list(grouped.values())
    features = []
    for indices in groups:
        f = np.zeros(14, dtype=np.int64)
        for i in indices:
            row = rows[i]
            with np.load(root / row["frames_npz"], allow_pickle=False) as m:
                ok = m["pose_valid"] & (m["image_status"] == "OK")
                valid = np.lib.stride_tricks.sliding_window_view(ok, 21).all(1)
                valid &= np.lib.stride_tricks.sliding_window_view(np.diff(m["timestamp_s"]) > 0, 20).all(1)
                f[dates.index(row["date"])] = 1
                f[6:9] += (row["nodule"], row["nipple"], row["both"])
                f[9:11] += (valid.sum(), row["frames"])
                for j, key in enumerate(("nodule_present", "nipple_present")):
                    f[11+j] += np.count_nonzero(np.diff(m[key].astype(int), prepend=0) > 0)
                f[13] += row["pose_missing"]
        features.append(f)
    return groups, np.stack(features)


def fit(train):
    physical, dt = zip(*train.iter_action_pairs())
    actions = np.concatenate(physical)
    low, high = np.quantile(actions, [0.01, 0.99], axis=0)
    constant = np.ptp(actions, axis=0) == 0
    stats = ActionStats((high + low) / 2, np.where(constant, 1, (high - low) / 2))
    norm = stats.normalize(actions).astype(np.float32)
    still = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=float)
    return stats, dict(
        unique_pairs=len(actions),
        constant=np.flatnonzero(constant).tolist(),
        stationary=stats.normalize(still).tolist(),
        out_of_range=(np.abs(norm) > 1).mean(0).tolist(),
        round_trip_max=float(np.abs(stats.denormalize(norm) - actions).max()),
        dt_min_p50_p99_max_s=np.quantile(np.concatenate(dt), [0, .5, .99, 1]).tolist(),
    )


def dump(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"))


def plan(root, private):
    index = (root / "index/sequences.jsonl").read_bytes()
    rows = [json.loads(line) for line in index.splitlines()]
    groups, features = make_groups(root, rows)
    split = group_split(features)
    summary = {}
    roster = {}
    for name, ids in split.items():
        entries = []
        for i in ids:
            group = secrets.token_hex(8)
            for row in groups[i]:
                entries.append(dict(take_id=secrets.token_hex(10), normal_index_row=row, group=group))
        source = ClinicalUSData(root, [TakeSelection(t["take_id"], t["normal_index_row"]) for t in entries])
        counts = source.window_counts()
        totals = features[ids].sum(0)
        if counts.eligible != totals[9]:
            raise ValueError("Independent window counts disagree")
        summary[name] = dict(
            people=len(ids), takes=len(entries), windows=asdict(counts), batch_people=totals[:6].tolist(),
            nodule_nipple_both=totals[6:9].tolist(), frames=int(totals[10]), events=totals[11:13].tolist(),
            missing=int(totals[13]), duration_s=sum(rows[e["normal_index_row"]]["span_s"] for e in entries),
        )
        if name == "train":
            stats, diagnostics = fit(source)
        roster[name] = entries
    mapping = dict(index_sha256=hashlib.sha256(index).hexdigest(), splits=roster)
    stats_dict = dict(center=stats.center.tolist(), scale=stats.scale.tolist())
    dump(private / "mapping.json", mapping)
    dump(private / "summary.json", dict(splits=summary, stats=stats_dict, diagnostics=diagnostics))
    print(json.dumps(summary))
    print(json.dumps(diagnostics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.private.stat().st_mode & 0o077 or args.private.resolve().is_relative_to(Path.cwd()):
        raise ValueError("A private directory outside the source checkout is required")
    plan(args.root, args.private)
