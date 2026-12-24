# SPDX-License-Identifier: OpenMDW-1.1
"""Rehearse the private-to-anonymous boundary with synthetic frames only."""
import hashlib
import io
import sys
import types
import zipfile

import numpy as np
import pytest

from examples.umift.clinical_us.export import write_take
from examples.umift.clinical_us.prepare import fit, group_split


def test_seeded_split_balances_dates_without_reusing_a_group():
    x = np.ones((71, 14), dtype=int)
    x[:, :6] = np.eye(6)[np.arange(len(x)) % 6]
    split = group_split(x)
    assert [len(split[k]) for k in ("train", "dev", "blind")] == [57, 7, 7]
    assert sorted(np.concatenate(list(split.values()))) == list(range(71))
    replay = group_split(x, seed=42)
    for k, participants in split.items():
        np.testing.assert_array_equal(replay[k], participants)
        assert x[participants, :6].sum(axis=0).min() > 0


def test_export_retains_pixels_and_relative_time_only(monkeypatch):
    frames = np.arange(3 * 600 * 650, dtype=np.uint8).reshape(3, 600, 650)
    poses = np.repeat(np.eye(4)[None], 3, axis=0)
    poses[:, 0, 3] = [130.3, 130.4, 131.2]
    m = dict(timestamp_s=np.array([198765.3, 198765.35, 198765.42]),
             image_status=np.array(["OK"] * 3), pose_valid=np.array([True, False, True]),
             tracker_from_plane_mm=poses, unexported="original-private-header")
    native = types.SimpleNamespace(metadata=lambda row, root: m, frames=lambda row, root: enumerate(frames))
    monkeypatch.setitem(sys.modules, "read_us_codex", native)
    row = dict(excluded=False, frames=3, sample="original-private-name")
    stream = io.BytesIO()
    info = write_take(None, row, "a" * 20, stream)
    assert info["pixel_sha256"] == hashlib.sha256(frames).hexdigest()
    with zipfile.ZipFile(stream) as z:
        assert sorted(z.namelist()) == ["frames.npy", "metadata.npz"]
        np.testing.assert_array_equal(np.load(io.BytesIO(z.read("frames.npy")), allow_pickle=False), frames)
        with np.load(io.BytesIO(z.read("metadata.npz")), allow_pickle=False) as meta:
            assert sorted(meta.files) == ["time_s", "tracker_from_plane_mm", "valid"]
            np.testing.assert_allclose(meta["time_s"], [0, .05, .12])
            np.testing.assert_array_equal(meta["valid"], m["pose_valid"])
            np.testing.assert_array_equal(meta["tracker_from_plane_mm"], poses)
    with pytest.raises(ValueError):
        write_take(None, row, "original-private-name", io.BytesIO())
    with pytest.raises(ValueError):
        write_take(None, dict(row, excluded=True), "a" * 20, io.BytesIO())


def test_quantiles_over_unique_pairs_without_clipping():
    actions = np.zeros((201, 10))
    actions[:, 0] = np.arange(201) / 1000
    actions[:, [3, 7]] = 1
    source = types.SimpleNamespace(iter_action_pairs=lambda: iter([(actions, np.full(201, 0.05))]))
    stats, audit = fit(source)
    assert audit["unique_pairs"] == 201
    transformed = stats.normalize(actions)
    assert transformed.max() > 1 and transformed.min() < -1
    np.testing.assert_allclose(transformed[[2, 198], 0], [-1, 1])
    assert np.count_nonzero(transformed[:, 1:]) == 0
    np.testing.assert_allclose(stats.denormalize(transformed), actions, atol=1e-15)
