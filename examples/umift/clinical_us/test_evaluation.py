# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations

import re
import shutil
import subprocess

import numpy as np
import pytest

from examples.umift.clinical_us import evaluation


def case():
    times = np.cumsum(np.tile([0.03, 0.061234, 0.05, 0.055], 4))
    target = np.broadcast_to(np.arange(16, dtype=np.float32)[:, None, None] + 40, (16, 12, 14)).copy()
    return target, times


def score(patient, error_correct=1, error_static=3, error_mismatch=4, error_copy=5):
    target, elapsed = case()
    return evaluation.score_window(
        patient_id=patient, target=target, correct=target + error_correct,
        static=None if error_static is None else target + error_static, mismatch=target + error_mismatch,
        copy=target + error_copy, elapsed_s=elapsed, ring_px=2,
    )


def test_per_frame_metrics_use_rois_and_actual_intervals():
    target, elapsed = case()
    nodule = np.zeros(target.shape, dtype=bool)
    nodule[:2, 2:5, 2:5] = True
    nipple = np.zeros_like(nodule)
    nipple[1:4, :3, :3] = True
    breakdown = evaluation.score_window(
        patient_id="p", target=target, correct=target.copy(), static=np.full_like(target, 39),
        mismatch=target + 2, copy=np.full_like(target, 39), elapsed_s=elapsed,
        nodule=nodule, nipple=nipple, ring_px=2, current=np.full_like(target[0], 39),
    )
    first, second = breakdown.frames[:2]
    assert first["dt_s"] == elapsed[0]
    assert first["branches"]["correct"]["whole_image"]["temporal_residual_8bit_s"] == 0.0
    assert first["branches"]["correct"]["nodule_inside"]["ssim"] == pytest.approx(1.0)
    assert "temporal_pixels" not in first["branches"]["correct"]["nodule_inside"]
    assert second["branches"]["static"]["nodule_inside"]["temporal_residual_8bit_s"] == pytest.approx(1 / 0.061234)
    assert second["branches"]["mismatch"]["unlabeled_background"]["mae_8bit"] == 2.0
    assert second["branches"]["static"]["nipple_box_with_background"]["pixels"] == 9
    assert second["branches"]["static"]["nodule_surround"]["pixels"] > 0


def test_patient_equal_weight_and_matched_pair_failures():
    # Patient A has more windows, but still contributes exactly half to the result.
    scores = [score("A", error_static=7)] * 4 + [
        score("B", error_correct=5, error_static=3),
        score("B", error_correct=9, error_static=None),
    ]
    result = evaluation.summarize_patients(scores, bootstrap_draws=500, seed=41, confidence=0.95)
    gains = result["paired_correct_vs"]["static"]
    assert result["patients"] == 2 and result["failed_windows"] == 1
    assert gains["anonymous_patient_gains_8bit"] == [-2.0, 6.0]
    assert gains["gain_8bit"] == 2.0
    assert gains["paired_windows"] == 5
    assert gains["ci_8bit"] == [-2.0, 6.0]
    assert gains["ci_crosses_zero"]
    assert result["failure_reasons_by_branch"]["static"] == {"missing_prediction": 1}
    assert "patient_id" not in str(result)


def test_candidate_filter_strict_gain_and_uncertainty():
    def means(scores):
        return evaluation.summarize_patients(scores, bootstrap_draws=200, seed=3, confidence=0.95)

    mixed = means([score("u1", error_static=7, error_copy=0), score("u2", error_correct=5, error_static=3)])
    tied = means([score("u1", error_static=1)])
    failed = means([score("u1", error_static=None)])
    ranking = evaluation.select_candidate(
        {"mixed": mixed, "tied": tied, "failed": failed},
        min_gain=0, max_failed_windows=0,
    )
    assert ranking["best_candidates"] == ["mixed"]
    assert ranking["candidates"]["mixed"]["flags"] == ["static_ci_includes_zero", "mismatch_ci_includes_zero"]
    assert ranking["candidates"]["tied"]["reasons"] == ["static_gain"]
    assert "failed_windows" in ranking["candidates"]["failed"]["reasons"]
    assert tied["paired_correct_vs"]["static"]["ci_8bit"] is None


def test_invalid_ranges_count_as_failures():
    target, elapsed = case()
    result = evaluation.score_window(
        patient_id="p", target=target, correct=target + 255,
        static=target[:13], mismatch=np.full_like(target, np.nan), copy=target, elapsed_s=elapsed, ring_px=1,
    )
    assert result.failures == {
        "correct": "image_outside_8bit_range",
        "static": "unexpected_image_shape",
        "mismatch": "invalid_image_values",
    }
    assert list(result.frames[0]["branches"]) == ["copy"]
    with pytest.raises(ValueError, match="increasing"):
        evaluation.score_window(
            patient_id="p", target=target, correct=target, static=target,
            mismatch=target, copy=target, elapsed_s=elapsed[::-1], ring_px=1,
        )


def test_six_panel_mp4_preserves_variable_time(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        ffmpeg = pytest.importorskip("imageio_ffmpeg").get_ffmpeg_exe()
    target, elapsed = case()
    path = tmp_path / "review.mp4"
    kwargs = dict(
        copy=target, base_correct=target + 1, correct=None, static=target + 4,
        mismatch=target + 3, target=target, elapsed_s=elapsed, output_root=tmp_path,
    )
    receipt = evaluation.render_six_panel(path, **kwargs)
    assert receipt["frames"] == 16
    assert path.stat().st_mode & 0o777 == 0o600
    decoded = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path), "-vf", "showinfo", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    coded_times = [int(pts) for pts in re.findall(r"n:\s*\d+\s+pts:\s*(\d+)\s", decoded.stderr)]
    assert coded_times == receipt["relative_pts_us"]
    with pytest.raises(ValueError, match="new MP4"):
        evaluation.render_six_panel(path, **kwargs)
    with pytest.raises(ValueError, match="authorized"):
        evaluation.render_six_panel(tmp_path.parent / "outside.mp4", **kwargs)


def test_long_review_preserves_anchor_irregular_pts_and_partial_tail(tmp_path):
    from types import SimpleNamespace

    av = pytest.importorskip("av")
    timestamps = [0, 55_000, 112_500, 177_000]
    path = tmp_path / "long.mp4"

    def part(times):
        target = np.full((len(times), 32, 32), 88, dtype=np.uint8)
        return SimpleNamespace(elapsed_s=np.asarray(times) * 1e-6, panels={"target": target, "copy": target})

    with evaluation.long_review(path, output_root=tmp_path) as append:
        append(part(timestamps[:3]))
        assert not path.exists()
        append(part(timestamps[3:]))
    with av.open(str(path)) as stream:
        decoded = list(stream.decode(video=0))
        assert [round(frame.pts * frame.time_base * 1_000_000) for frame in decoded] == timestamps
    with pytest.raises(ValueError, match="increase"):
        with evaluation.long_review(tmp_path / "invalid.mp4", output_root=tmp_path) as append:
            append(part([0, 55_000]))
            append(part([55_000]))
    assert list(tmp_path.iterdir()) == [path]
