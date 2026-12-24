# SPDX-License-Identifier: OpenMDW-1.1

"""Synthetic metadata-only case roster tests."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from examples.umift.clinical_us.cases import build_cases
from examples.umift.clinical_us.data import ClinicalUSData, TakeSelection, WindowRef


def _native_take(root, ordinal, count, direction, *, gap=None, constant=False):
    folder = root / "samples" / f"ORIGINAL_PRIVATE_{ordinal}"
    folder.mkdir(parents=True)
    metadata = folder / "timing.npz"
    times = np.arange(count, dtype=np.float64) / 20
    step = np.full(count, 0.5) if constant else np.linspace(0.25, 1.2, count)
    poses = np.repeat(np.eye(4)[None], count, axis=0)
    poses[:, 0, 3] = direction * np.cumsum(step)
    valid = np.ones(count, dtype=bool)
    if gap:
        valid[slice(*gap)] = False
        poses[~valid] = np.nan
    nodule = np.zeros(count, dtype=np.int8)
    nipple = np.zeros(count, dtype=bool)
    for start, stop, category in ((40, 60, 1), (100, 120, 2), (160, 180, 3)):
        if category & 1:
            nodule[start:stop] = 1
        if category & 2:
            nipple[start:stop] = True
    np.savez(
        metadata,
        frame=np.arange(count),
        timestamp_s=times,
        image_status=np.full(count, "OK"),
        tracker_from_plane_mm=poses,
        pose_valid=valid,
        mha_payload_offset=1,
        mha_compressed=False,
        nodule_label_valid=np.ones(count, dtype=bool),
        nipple_label_valid=np.ones(count, dtype=bool),
        nodule_present=nodule,
        nipple_present=nipple,
    )
    return {
        "frames": count,
        "excluded": False,
        "mha": str((folder / "image.mha").relative_to(root)),
        "frames_npz": str(metadata.relative_to(root)),
        "masks_zip": str((folder / "labels.zip").relative_to(root)),
        "mask_pattern": "mask_{frame:06d}.png",
        "sample": f"ORIGINAL_PRIVATE_{ordinal}",
        "date": "CAPTURE_DATE_SECRET",
    }


def _mapping(root, outside, rows, entries):
    folder = root / "index"
    folder.mkdir()
    index = folder / "sequences.jsonl"
    index.write_text("".join(json.dumps(row) + "\n" for row in rows))
    path = outside / "mapping.json"
    path.write_text(json.dumps({
        "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
        "splits": {"dev": entries},
    }))
    return path


def _entry(row, take, group):
    return {"normal_index_row": row, "take_id": take, "group": group}


def test_roster_covers_each_patient_strata_and_longest_segments(tmp_path):
    root = tmp_path / "source"
    rows = [
        _native_take(root, 0, 260, -1, gap=(24, 27)),
        _native_take(root, 1, 250, 1, gap=(130, 137)),
        _native_take(root, 2, 220, 1),
    ]
    entries = [_entry(1, "z1", "group_z"), _entry(2, "z2", "group_z"), _entry(0, "a1", "group_a")]
    mapping = _mapping(root, tmp_path, rows, entries)
    assert not list(root.rglob("*.mha"))
    roster = build_cases(root, mapping, split="dev")
    assert roster == build_cases(root, mapping, split="dev")
    assert roster["diagnostics"]["complete"]
    assert roster["split"] == "dev"
    assert len(roster["windows"]) == 16
    assert {item["take_id"] for item in roster["windows"][:8]} <= {"z1", "z2"}
    assert {item["take_id"] for item in roster["windows"][8:]} == {"a1"}
    for person in roster["diagnostics"]["people"]:
        assert person["selected_short_windows"] == 8
        assert all(person["selected_strata"]["time"].values())
        assert person["selected_strata"]["speed"]["slow"] > 0
        assert person["selected_strata"]["speed"]["fast"] > 0
        assert all(person["selected_strata"]["event"].values())
        assert person["forecastable_long_starts"] == 3
        assert person["selected_same_frame_cooccurrence"] > 0
    assert roster["long_cases"] == [
        *[{"take_id": "z2", "segment_start": 0, "percent": pct} for pct in (0, 33, 67)],
        *[{"take_id": "a1", "segment_start": 27, "percent": pct} for pct in (0, 33, 67)],
    ]
    assert roster["diagnostics"]["short_mismatch"]["coverage"] == 1
    assert roster["diagnostics"]["long_mismatch"]["no_eligible_donor"] >= 1
    assert roster["diagnostics"]["short_mismatch"]["max_direction_cosine"] <= 0
    text = json.dumps(roster)
    assert not any(value in text for value in ("normal_index_row", "ORIGINAL_PRIVATE", "CAPTURE_DATE_SECRET", "group_z"))

    source = ClinicalUSData(root, [TakeSelection(item["take_id"], item["normal_index_row"]) for item in entries])
    approved = set(source.iter_windows())
    assert {WindowRef(**item) for item in roster["windows"]} <= approved


def test_rerandomizing_ids_does_not_change_selection_or_tie_breaking(tmp_path):
    root = tmp_path / "source"
    rows = [_native_take(root, i, 210, 1, constant=True) for i in range(2)]
    mapping = _mapping(root, tmp_path, rows, [_entry(1, "z", "only"), _entry(0, "a", "only")])
    first = build_cases(root, mapping, split="dev")
    payload = json.loads(mapping.read_text())
    payload["splits"]["dev"] = [_entry(1, "a", "changed"), _entry(0, "z", "changed")]
    mapping.write_text(json.dumps(payload))
    second = build_cases(root, mapping, split="dev")
    swapped = {"z": "a", "a": "z"}
    for collection in ("windows", "long_cases"):
        assert [{**case, "take_id": swapped[case["take_id"]]} for case in first[collection]] == second[collection]
    assert first["long_cases"][0]["take_id"] == "z"
    assert first["diagnostics"] == second["diagnostics"]
    assert first["diagnostics"]["short_mismatch"]["no_eligible_donor"] == 8
    assert first["diagnostics"]["short_selected_strata"]["speed"] == {"slow": 0, "median": 8, "fast": 0}
    assert first["diagnostics"]["people"][0]["selected_overlapping_pairs"] == 0


def test_insufficient_windows_and_long_targets_are_reported_without_dropping_patients(tmp_path):
    root = tmp_path / "source"
    rows = [_native_take(root, 0, 24, 1), _native_take(root, 1, 1, -1)]
    mapping = _mapping(root, tmp_path, rows, [_entry(0, "four", "p1"), _entry(1, "tiny", "p2")])
    roster = build_cases(root, mapping, split="dev")
    diagnostics = roster["diagnostics"]
    assert not diagnostics["complete"]
    assert diagnostics["patients"] == 2
    assert Counter(item["take_id"] for item in roster["windows"]) == {"four": 4}
    assert Counter(item["take_id"] for item in roster["long_cases"]) == {"four": 3, "tiny": 3}
    assert diagnostics["people"][1]["eligible_short_windows"] == 0
    assert diagnostics["people"][1]["forecastable_long_starts"] == 0
    assert diagnostics["long_mismatch"]["no_forecast_targets"] == 3
    assert diagnostics["short_mismatch"]["coverage"] == 0


def test_changed_normal_index_and_missing_audit_are_rejected(tmp_path):
    root = tmp_path / "source"
    row = _native_take(root, 0, 40, 1)
    mapping = _mapping(root, tmp_path, [row], [_entry(0, "take1", "p1")])
    index = root / "index" / "sequences.jsonl"
    original = index.read_bytes()
    index.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="no longer matches"):
        build_cases(root, mapping, split="dev")
    index.write_bytes(original)
    metadata = root / Path(row["frames_npz"])
    with np.load(metadata, allow_pickle=False) as arrays:
        fields = dict(arrays)
    fields["nodule_label_valid"][10] = False
    np.savez(metadata, **fields)
    with pytest.raises(ValueError, match="audited event fields"):
        build_cases(root, mapping, split="dev")
