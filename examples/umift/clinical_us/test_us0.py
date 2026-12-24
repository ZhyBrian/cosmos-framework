# SPDX-License-Identifier: OpenMDW-1.1

"""Small CPU-only checks of the US-0 audit and its negative control."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from examples.umift.clinical_us import us0


class FakeWan:
    """Satisfy the native codec shape contract while making cache resets observable."""

    def __init__(self, leaky=False):
        self.leaky = leaky
        self.calls = []
        self.last_input = None

    def clear_encoder_cache(self):
        self.last_input = None

    def encode(self, video):
        assert self.last_input is None
        self.last_input = video.clone()
        self.calls.append(video.shape[2])
        prefix = video[:, :1, ::4, ::16, ::16]
        if self.leaky and video.shape[2] > 5:
            prefix = prefix + video[:, :, 5:].mean()
        return prefix.expand(-1, 48, -1, -1, -1).contiguous()

    def decode(self, latent, clear_decoder_cache):
        assert clear_decoder_cache
        assert latent.shape[2] == 6
        video = self.last_input.clone()
        if len(self.calls) % 3 == 0:
            # The fixture reconstructs the real video when the full latent is supplied.
            # For this stand-in we undo the known replacement performed on the last call.
            video[:, :, 5:] *= -1
        return video


def sample():
    rng = np.random.default_rng(5)
    video = rng.integers(0, 256, size=(21, 63, 61), dtype=np.uint8)
    nodule = np.zeros_like(video, dtype=bool)
    nipple = np.zeros_like(video, dtype=bool)
    nodule[6:9, 4:7, 6:9] = True
    nipple[7:10, :3, 1:7] = True
    interpolated = np.zeros(21, dtype=bool)
    interpolated[8:10] = True
    return video, (nodule, nipple, interpolated)


def settings(**overrides):
    return SimpleNamespace(**dict(
        {"pad_multiple": 32, "resize_long_edge": None, "device": "cpu", "prefix_atol": 0.0, "ring_px": 3},
        **overrides,
    ))


def test_symmetric_padding_and_native_roundtrip():
    geometry = us0.Geometry.make((600, 650), 32, None)
    assert geometry.padding == (4, 4, 11, 11)
    native = np.arange(600 * 650, dtype=np.uint8).reshape(1, 600, 650)
    canvas = geometry.pad_uint8(native)
    assert canvas.shape == (1, 608, 672)
    assert np.count_nonzero(canvas) == np.count_nonzero(native)
    np.testing.assert_array_equal(geometry.crop(canvas), native)
    frames = np.arange(256, dtype=np.uint8).reshape(1, 16, 16)
    geometry = us0.Geometry.make((16, 16), 32, None)
    wrapped = geometry.encode(frames)
    assert wrapped.shape == (1, 3, 1, 32, 32)
    assert (wrapped[..., :8, :] == -1).all()
    np.testing.assert_array_equal(np.rint(geometry.restore(wrapped)), frames)
    np.testing.assert_array_equal(geometry.crop(geometry.pad_uint8(frames)), frames)


def test_causal_prefix_and_future_leak_detection():
    raw, masks = sample()
    codec = FakeWan()
    _, _, prefix, geometry = us0.evaluate_window(codec, raw, masks, settings())
    assert codec.calls == [5, 21, 21]
    assert prefix["passed"]
    assert set(prefix["max_abs"].values()) == {0}
    assert geometry["native_geometry_exact_after_rounding"]
    assert geometry["full_latent_shape"] == [1, 48, 6, 4, 4]
    assert geometry["mean_rgb_channel_spread_8bit"] == 0
    _, _, bad, _ = us0.evaluate_window(FakeWan(leaky=True), raw, masks, settings())
    assert not bad["passed"]
    assert bad["max_abs"]["full_vs_replaced"] > 0


def test_metrics_roi_supports_and_copy_control():
    raw, masks = sample()
    _, metrics, _, _ = us0.evaluate_window(FakeWan(), raw, masks, settings())
    nodule_future = ("future", "nodule_inside")
    assert metrics["wan_vae"][(*nodule_future, "gray_mae_8bit")][0] == pytest.approx(0, abs=2e-5)
    assert metrics["wan_vae"][(*nodule_future, "ssim")][0] == pytest.approx(1)
    assert metrics["wan_vae"][(*nodule_future, "histogram_tv_16bins")] == (0.0, 3)
    assert metrics["wan_vae"][("future", "nipple_key_box", "gray_mae_8bit")][1] == 1
    assert metrics["wan_vae"][("future", "nipple_interpolated_box", "gray_mae_8bit")][1] == 2
    assert metrics["wan_vae"][("future", "nodule_inside", "frame_delta_residual_8bit")][1] == 2
    score = metrics["copy_current"]
    assert score[("future", "unlabeled_background", "gray_mae_8bit")][0] > 0
    assert score[("future_group_boundary", "whole_image", "candidate_abs_frame_delta_8bit")] == (0.0, 4)
    assert all(key[0] not in ("history", "all_frames") for key in score)
    expected = {"has_nodule", "nodule_event_2_to_4_frames", "nipple_at_image_edge",
                "has_key_nipple_box", "has_interpolated_nipple_box", "nodule_and_nipple_same_frame"}
    assert set(us0._window_strata(*masks)) == expected


def test_resize_and_unknown_interpolation():
    raw, (nodule, nipple, _) = sample()
    masks = nodule, nipple, None
    pictures, scores, _, geometry = us0.evaluate_window(FakeWan(), raw, masks, settings(resize_long_edge=40))
    assert pictures["wan_vae"].shape == raw.shape
    assert geometry["content_hw"] == [40, 39]
    assert geometry["native_geometry_exact_after_rounding"] is None
    assert scores["wan_vae"][("future", "nipple_box_interpolation_unknown", "gray_mae_8bit")][1] == 3
    assert not any(key[1] == "nipple_key_box" for key in scores["wan_vae"])
    assert "has_nipple_box_interpolation_unknown" in us0._window_strata(*masks)


def test_review_png_and_nas_guard(tmp_path, monkeypatch):
    raw, masks = sample()
    pictures, _, _, _ = us0.evaluate_window(FakeWan(), raw, masks, settings())
    rows = us0._review_rows(pictures, masks[:2], 4, 3, 1024)
    assert [name for name, _ in rows] == ["Full frame", "Nodule", "Nipple box"]
    assert np.array_equal(np.asarray(rows[0][1][0]), raw[4])
    destination = tmp_path / "review.png"
    with pytest.raises(ValueError, match="mounted"):
        us0.write_review_png(destination, pictures, masks[:2], (4, 8), 3)
    monkeypatch.setattr(us0, "_nas_png_path", lambda path: path)
    us0.write_review_png(destination, pictures, masks[:2], (4, 8), 3)
    with Image.open(destination) as sheet:
        assert sheet.mode == "L"
        assert sheet.width == 4 * raw.shape[-1]
        assert not sheet.info
    assert destination.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        us0.write_review_png(destination, pictures, masks[:2], (4, 8), 3)


def test_dev_cli_uses_explicit_selection_and_anonymous_output(tmp_path, monkeypatch, capsys):
    video, labels = sample()
    take = tmp_path / "take-to-hide"
    take.mkdir()
    np.save(take / "frames.npy", video)
    np.save(take / "nodule.npy", labels[0])
    np.save(take / "nipple.npy", labels[1])
    np.savez(
        take / "metadata.npz",
        time_s=np.arange(21, dtype=float) / 20,
        tracker_from_plane_mm=np.tile(np.eye(4), (21, 1, 1)),
        valid=np.ones(21, dtype=bool),
    )
    selection = tmp_path / "private_selection.json"
    selection.write_text(json.dumps({
        "split": "dev",
        "takes": [{"take_id": "take-to-hide"}],
        "windows": [{"take_id": "take-to-hide", "start": 0, "strata": ["weak_nodule", "batch_1"]}],
    }))
    weights = tmp_path / "mock.pth"
    weights.write_bytes(b"fake-local-weights")
    monkeypatch.setattr(us0, "_load_wan", lambda *args: FakeWan())
    monkeypatch.setattr(sys, "argv", [
        "us0", "--root", str(tmp_path), "--selection", str(selection), "--vae", str(weights),
        "--device", "cpu", "--dtype", "float32", "--encode-chunk-frames", "4", "--prefix-atol", "0",
        "--prefix-tolerance-source", "exact-equality on CPU fixture", "--pad-multiple", "32", "--ring-px", "3",
    ])
    assert us0.main() == 0
    report = capsys.readouterr().out
    assert "take-to-hide" not in report
    assert "private_selection" not in report
    assert "mock.pth" not in report
    results = json.loads(report)
    assert results["windows"] == 1
    assert results["coverage"]["weak_nodule"] == 1
    assert results["prefix"]["passed"]
    assert results["geometry_and_rgb"][0]["future_duration_s"] == pytest.approx(0.8)
    assert results["coverage"]["has_nipple_box_interpolation_unknown"] == 1
