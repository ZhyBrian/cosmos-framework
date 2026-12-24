# SPDX-License-Identifier: OpenMDW-1.1

"""Synthetic paired benchmark checks; no model, external data or video writer."""

import numpy as np
import pytest

from examples.umift.clinical_us.benchmark import (
    SAMPLING_STEPS,
    LongCase,
    build_long_pool,
    build_short_pool,
    evaluate_long,
    evaluate_short,
    summarize_benchmark,
)
from examples.umift.clinical_us.data import ActionStats, ClinicalUSData, TakeSelection, WindowRef
from examples.umift.clinical_us.rollout import static_actions

GROUPS = {"scan_a": "person_a", "scan_b": "person_b", "scan_c": "person_a"}
H, W = 6, 7
SPLIT = "dev"


def _source(tmp_path, n=35):
    time = np.r_[0, np.cumsum(np.resize([0.04, 0.06], n - 1))]
    for take_id, direction in (("scan_a", 1), ("scan_b", -1), ("scan_c", 1)):
        path = tmp_path / take_id
        path.mkdir()
        frames = np.broadcast_to((110 + direction * np.arange(n))[:, None, None], (n, H, W)).astype(np.uint8)
        poses = np.repeat(np.eye(4)[None], n, axis=0)
        poses[:, 0, 3] = direction * np.arange(n)
        np.save(path / "frames.npy", frames)
        np.savez(path / "metadata.npz", time_s=time, tracker_from_plane_mm=poses, valid=np.ones(n, dtype=bool))
        nodule = np.zeros_like(frames, dtype=bool)
        nodule[:, 2:4, 3:5] = True
        np.save(path / "nodule.npy", nodule)
        np.save(path / "nipple.npy", np.zeros_like(nodule))
    scale = np.ones(10)
    scale[:3] = 0.001
    stats = ActionStats(static_actions(1)[0], scale)
    return ClinicalUSData(tmp_path, [TakeSelection(take) for take in GROUPS], action_stats=stats, max_dt_s=0.1)


def _video(history, steps):
    anchors = history[-1].astype(np.float64)
    steps = np.broadcast_to(steps, (16,))
    return np.rint(anchors[None] + np.cumsum(steps)[:, None, None]).clip(0, 255).astype(np.uint8)


def _summary(results):
    return summarize_benchmark(results, bootstrap_draws=25, seed=27, confidence=0.90)


def _common(pool, predictor):
    return dict(
        groups=GROUPS, split=SPLIT, donor_pool=pool, predictor=predictor,
        seeds=(17,), ring_px=1, max_direction_cosine=0,
    )


def test_short_same_noise_roi_baseline_and_six_panel_truth(tmp_path):
    source = _source(tmp_path)
    refs = (WindowRef("scan_a", 0), WindowRef("scan_b", 0), WindowRef("scan_c", 0))
    pool = build_short_pool(source, refs, groups=GROUPS, split=SPLIT)
    calls, video = [], []

    def predictor(history, actions, seed):
        calls.append((seed, history[-1, 0, 0], actions[0, 0]))
        assert history.shape == (5, H, W) and history.dtype == np.uint8
        assert actions.shape == (16, 10) and actions.dtype == np.float32
        return _video(history, actions[:, 0])

    def baseline(history, actions, seed):
        callbacks = (seed, history[-1, 0, 0], actions[0, 0])
        assert callbacks == calls[0]
        return _video(history, 2)

    result, = evaluate_short(
        source, refs[:1], **_common(pool, predictor), base_predictor=baseline, use_labels=True, video_sink=video.append,
    )
    assert SAMPLING_STEPS == 30
    assert calls == [(17, 114, 1), (17, 114, 0), (17, 114, -1)]
    assert result.mismatch["donor_index"] == 1
    frame = result.score.frames[0]
    assert frame["branches"]["correct"]["whole_image"]["mae_8bit"] == 0
    assert frame["branches"]["static"]["nodule_inside"]["mae_8bit"] == 1
    assert frame["branches"]["mismatch"]["whole_image"]["mae_8bit"] == 2
    assert result.base_score.frames[0]["branches"]["correct"]["whole_image"]["mae_8bit"] == 1
    block, = video
    assert tuple(block.panels) == ("copy", "base_correct", "correct", "static", "mismatch", "target")
    np.testing.assert_array_equal(block.frame_indices, np.arange(5, 21))
    np.testing.assert_array_equal(block.panels["correct"], block.panels["target"])
    np.testing.assert_allclose(block.elapsed_s[-1], 0.8)
    report = _summary([result])
    assert report["paired_correct_vs"]["static"]["gain_8bit"] == 8.5
    assert report["paired_correct_vs"]["mismatch"]["gain_8bit"] == 17
    assert report["paired_metrics"]["base_correct"]["whole_image"]["mae_8bit"]["gain"] == 8.5


def test_shards_reuse_pool_and_merge_by_patient(tmp_path):
    source = _source(tmp_path)
    refs = (WindowRef("scan_a", 0), WindowRef("scan_b", 0), WindowRef("scan_c", 0))
    pool = build_short_pool(source, refs, groups=GROUPS, split=SPLIT)

    def predictor(history, actions, seed):
        return _video(history, actions[:, 0])

    merged = [
        *evaluate_short(source, refs[:1], **_common(pool, predictor)),
        *evaluate_short(source, refs[1:], **_common(pool, predictor)),
    ]
    full = list(evaluate_short(source, refs, **_common(pool, predictor)))
    assert _summary(merged[::-1]) == _summary(full)
    assert _summary(full)["patients"] == 2
    assert _summary(full)["paired_correct_vs"]["mismatch"]["paired_windows"] == 3
    assert [result.mismatch["donor_index"] for result in full] == [1, 0, 1]
    with pytest.raises(ValueError, match="multiple shard results"):
        _summary([merged[0], merged[0]])
    reordered = pool[1], pool[0], pool[2]
    altered, = evaluate_short(source, refs[1:2], **_common(reordered, predictor))
    with pytest.raises(ValueError, match="same ordered donor pool"):
        _summary([merged[0], altered])


def test_missing_mismatch_stays_in_denominator_and_baseline_only(tmp_path):
    source = _source(tmp_path)
    ref = WindowRef("scan_a", 0)
    pool = build_short_pool(source, [WindowRef("scan_c", 0)], groups=GROUPS, split=SPLIT)
    calls = []

    def predictor(history, actions, seed):
        calls.append((seed, actions[:, 0].copy()))
        return _video(history, actions[:, 0])

    result, = evaluate_short(source, [ref], **_common(pool, predictor))
    assert result.score.failures == {"mismatch": "no_eligible_mismatch"}
    assert _summary([result])["coverage"]["branches"]["mismatch"]["forecast_coverage"] == 0
    calls.clear()
    base, = evaluate_short(source, [ref], **_common(pool, predictor), base_only=True)
    assert len(calls) == 1 and calls[0][0] == 17
    np.testing.assert_array_equal(calls[0][1], 1)
    assert base.base_score.frames[0]["branches"]["correct"]["whole_image"]["mae_8bit"] == 0


def test_long_streaming_anchor_branch_feedback_and_partial_pairing(tmp_path, monkeypatch):
    source = _source(tmp_path)
    cases = (LongCase("scan_a", 0, 0), LongCase("scan_b", 0, 0))
    pool = build_long_pool(source, cases, groups=GROUPS, split=SPLIT)
    history_reader = source.read_history
    reads, calls, blocks = [], [], []

    def read_bounded(ref, length=5):
        assert length <= 5
        reads.append((ref.start, length))
        return history_reader(ref, length)

    def no_full_reads(*args):
        pytest.fail("long evaluation must never materialize a full source window")

    monkeypatch.setattr(source, "read_history", read_bounded)
    monkeypatch.setattr(source, "read_training", no_full_reads)

    def predictor(history, actions, seed):
        direction = actions[0, 0]
        calls.append((seed, int(history[-1, 0, 0]), int(direction), int((actions[:, 0] != 0).sum())))
        if direction == 0 and seed != 17:
            raise RuntimeError("synthetic static failure")
        return _video(history, np.where(actions[:, 0] > 0, 5, actions[:, 0]))

    result, = evaluate_long(
        source, cases[:1], **_common(pool, predictor), pad_dt_s=0.05, video_sink=blocks.append,
    )
    assert reads[0] == (0, 1)
    assert [block.frame_indices.tolist() for block in blocks] == [list(range(17)), list(range(17, 33)), [33, 34]]
    assert [call[0] for call in calls[:3]] == [17, 17, 17]
    assert len(set(call[0] for call in calls[3:6])) == 1
    assert calls[3][1] == 190  # Correct branch generated 16 increments of five.
    assert calls[4][1] == 110  # Static branch fed back its own unchanged history.
    assert calls[5][1] == 94   # Mismatch branch fed back its own backwards motion.
    assert calls[-2][3] == calls[-1][3] == 2  # All remaining steps are physical identity.
    assert result.score.failures == {"static": "predictor_error"}
    assert result.coverage["initial_padding"] == 4
    assert result.coverage["expected_targets"] == 34
    assert result.coverage["branches"]["static"]["covered_targets"] == 16
    assert result.coverage["branches"]["correct"]["tail_targets"] == 2
    boundary = result.score.frames[16]
    assert (boundary["native_frame"], boundary["block"], boundary["phase"]) == (17, 1, 0)
    assert boundary["reference_speed_m_s"] == pytest.approx(0.025)
    assert boundary["branches"]["correct"]["whole_image"]["temporal_residual_8bit_s"] == pytest.approx(100)
    summary = _summary([result])
    assert summary["paired_correct_vs"]["static"]["gain_8bit"] == -25.5
    assert summary["paired_correct_vs"]["static"]["paired_frames"] == 16
    assert summary["long_block_metrics"]["full"]["paired_metrics"]["static"]["whole_image"]["mae_8bit"]["gain"] == -25.5
    assert "static" not in summary["long_block_metrics"]["tail"]["paired_metrics"]


def test_long_baseline_only_replays_same_seed_history_and_controls(tmp_path):
    source = _source(tmp_path)
    cases = (LongCase("scan_a", 0, 33), LongCase("scan_b", 0, 0))
    pool = build_long_pool(source, cases, groups=GROUPS, split=SPLIT)
    first, second, blocks = [], [], []

    def baseline(log):
        def predict(history, actions, seed):
            log.append((seed, history.copy(), actions.copy()))
            return _video(history, actions[:, 0])
        return predict

    result, = evaluate_long(source, cases[:1], **_common(pool, baseline(first)), pad_dt_s=0.05, base_only=True)
    combined, = evaluate_long(
        source, cases[:1], **_common(pool, baseline([])), pad_dt_s=0.05,
        base_predictor=baseline(second), video_sink=blocks.append,
    )
    assert result.coverage["initial_padding"] == 0
    assert result.base_score.failures == {}
    assert combined.mismatch["donor_index"] == 1
    assert len(first) == len(second) == 2
    for a, b in zip(first, second, strict=True):
        assert a[0] == b[0]
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2], b[2])
    assert blocks[0].frame_indices[0] == 11
    assert blocks[1].frame_indices[-1] == 34
    np.testing.assert_array_equal(blocks[0].panels["base_correct"], blocks[0].panels["target"])
