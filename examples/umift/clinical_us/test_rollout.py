# SPDX-License-Identifier: OpenMDW-1.1
"""Synthetic checks for long-horizon causality and paired motion controls."""

import numpy as np
import pytest

from examples.umift.clinical_us.data import ActionStats, ClinicalUSData, TakeSelection
from examples.umift.clinical_us.rollout import (
    MotionTrajectory,
    choose_mismatch,
    rollout_start,
    run_rollout,
    static_actions,
)


def _source(tmp_path, *, missing=(), count=64, time_break=None):
    directory = tmp_path / "scan"
    directory.mkdir()
    frames = np.broadcast_to(np.arange(count, dtype=np.uint8)[:, None, None], (count, 2, 3)).copy()
    time = np.r_[0, np.cumsum(np.resize([0.04, 0.06], count - 1))]
    if time_break is not None:
        time[time_break:] += 0.2
    poses = np.repeat(np.eye(4)[None], count, axis=0)
    poses[:, 0, 3] = np.arange(count)
    valid = np.ones(count, dtype=bool)
    valid[list(missing)] = False
    poses[~valid] = np.nan
    np.save(directory / "frames.npy", frames)
    np.savez(directory / "metadata.npz", time_s=time, tracker_from_plane_mm=poses, valid=valid)
    stats = ActionStats(static_actions(1)[0], np.full(10, 2))
    return ClinicalUSData(tmp_path, [TakeSelection("scan")], max_dt_s=0.1, action_stats=stats), frames, time


def test_segments_percentages_and_no_filling_across_gaps(tmp_path):
    source, _, time = _source(tmp_path, missing=(42,), time_break=50)
    segments = list(source.iter_segments("scan"))
    assert [(seg.first, seg.stop) for seg in segments] == [(0, 42), (43, 50), (50, 64)]
    assert [rollout_start(segments[0], pct) for pct in (0, 33, 67)] == [0, 14, 27]
    assert [rollout_start(segments[1], pct) for pct in (0, 33, 67)] == [43, 45, 47]
    for segment in segments:
        np.testing.assert_allclose(segment.elapsed_s, time[segment.first:segment.stop] - time[segment.first])
        assert len(segment.physical_actions) == segment.stop - segment.first - 1


def test_rollout_feedback_motion_tail_and_true_time(tmp_path):
    source, frames, time = _source(tmp_path, missing=(42,))
    segment = next(source.iter_segments("scan"))
    histories, blocks = [], []

    def generate(window, block):
        histories.append(window.history.copy())
        blocks.append(block)
        assert not hasattr(window, "future")
        valid = block.valid_targets
        target = block.target_frames[valid]
        np.testing.assert_allclose(window.action_dt_s[valid], time[target] - time[target - 1])
        np.testing.assert_allclose(window.physical_actions[valid, 0], 0.001)
        np.testing.assert_allclose(window.actions[valid, 0], 0.0005)
        np.testing.assert_array_equal(window.physical_actions[~valid], static_actions(int((~valid).sum())))
        np.testing.assert_array_equal(window.actions[~valid], 0)
        np.testing.assert_array_equal(window.action_dt_s[~valid], 0.05)
        # Pixels are intentionally different from source frames to detect leakage.
        return np.broadcast_to((100 + np.arange(16) + 16 * block.index).astype(np.uint8)[:, None, None], (16, 2, 3))

    result = run_rollout(source, segment, percent=0, generate=generate, pad_dt_s=0.05)
    assert result.expected_targets == result.covered_targets == 41
    assert result.expected_blocks == result.completed_blocks == 3
    assert result.initial_padding == 4
    assert result.tail_targets == result.covered_tail_targets == 9
    assert result.failure is None
    assert result.forecast_coverage == 1
    assert result.take_coverage == 42 / 64
    assert result.planned_duration_s == result.covered_duration_s == time[41]
    np.testing.assert_array_equal(result.frame_indices, np.arange(42))
    np.testing.assert_allclose(result.elapsed_s, time[:42])
    np.testing.assert_array_equal(result.video[0], frames[0])
    np.testing.assert_array_equal(result.video[1:, 0, 0], np.arange(100, 141))
    np.testing.assert_array_equal(histories[0][:, 0, 0], [0] * 5)
    np.testing.assert_array_equal(histories[1][:, 0, 0], np.arange(111, 116))
    np.testing.assert_array_equal(histories[2][:, 0, 0], np.arange(127, 132))
    np.testing.assert_array_equal(blocks[0].target_frames, np.arange(1, 17))
    np.testing.assert_array_equal(blocks[1].target_frames, np.arange(17, 33))
    np.testing.assert_array_equal(blocks[2].target_frames, np.r_[np.arange(33, 42), [-1] * 7])


def test_nonzero_start_static_and_branch_failure_preserve_denominator(tmp_path):
    source, frames, time = _source(tmp_path)
    segment = next(source.iter_segments("scan"))
    current = rollout_start(segment, 33)
    after_start = segment.stop - current - 1
    actions = static_actions(after_start)

    def fail_second(window, block):
        if block.index == 1:
            raise RuntimeError("synthetic failure")
        np.testing.assert_array_equal(window.history, frames[current - 4:current + 1])
        np.testing.assert_array_equal(window.physical_actions, static_actions(16))
        np.testing.assert_array_equal(window.actions, 0)
        np.testing.assert_allclose(
            window.history_elapsed_s, time[current - 4:current + 1] - time[current]
        )
        return np.ones((16, 2, 3), dtype=np.uint8)

    result = run_rollout(source, segment, percent=33, generate=fail_second, pad_dt_s=0.05, physical_actions=actions)
    assert result.initial_padding == 0
    assert result.failed_block == 1
    assert result.failure == "generator_runtime_error"
    assert result.expected_targets == after_start
    assert result.covered_targets == 16
    assert result.forecast_coverage == 16 / after_start
    assert result.covered_tail_targets == 0
    assert result.covered_duration_s == time[current + 16] - time[current]
    assert result.planned_duration_s == time[-1] - time[current]


def test_short_segment_and_67_percent_anchor(tmp_path):
    source, frames, _ = _source(tmp_path, missing=(3,), count=5)
    segment, singleton = source.iter_segments("scan")

    def one_target(window, block):
        np.testing.assert_array_equal(window.history[:, 0, 0], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(block.target_frames, [2] + [-1] * 15)
        return np.full((16, 2, 3), 99, dtype=np.uint8)

    result = run_rollout(source, segment, percent=67, generate=one_target, pad_dt_s=0.05)
    assert result.initial_padding == 3
    assert result.expected_targets == result.covered_targets == result.covered_tail_targets == 1
    np.testing.assert_array_equal(result.video[0], frames[1])
    np.testing.assert_array_equal(result.video[1], 99)
    np.testing.assert_array_equal(result.frame_indices, [1, 2])

    def no_op(*args):
        pytest.fail("generator must not be called with no remaining targets")

    result = run_rollout(source, singleton, percent=67, generate=no_op, pad_dt_s=0.05)
    assert result.initial_padding == 4
    assert result.expected_targets == result.covered_targets == result.expected_blocks == 0
    assert result.forecast_coverage is None
    np.testing.assert_array_equal(result.video[0], frames[4])
    np.testing.assert_array_equal(result.frame_indices, [4])


def test_rollout_can_continue_when_original_future_is_physically_absent(tmp_path):
    source, frames, _ = _source(tmp_path, count=34)
    segment = next(source.iter_segments("scan"))

    def generate(window, block):
        return np.repeat(window.history[-1:] + 2, 16, axis=0)

    expected = run_rollout(source, segment, percent=0, generate=generate, pad_dt_s=0.05)
    with (tmp_path / "scan" / "frames.npy").open("r+b") as stream:
        assert np.lib.format.read_magic(stream) == (1, 0)
        np.lib.format.read_array_header_1_0(stream)
        stream.truncate(stream.tell() + frames[0].nbytes)
    actual = run_rollout(source, segment, percent=0, generate=generate, pad_dt_s=0.05)
    np.testing.assert_array_equal(actual.video, expected.video)
    assert actual.covered_targets == 33


def test_mismatch_filters_people_split_length_and_direction_and_matches_speed():
    def motion(subject, split, x, steps=16, dt=0.05):
        actions = static_actions(steps)
        actions[:, 0] = x
        return MotionTrajectory(subject, split, actions, np.full(steps, dt))

    reference = motion("p1", "dev", 0.002)
    donors = [
        motion("p1", "dev", -0.002),
        motion("other_split", "train", -0.002),
        motion("same_direction", "dev", 0.002),
        motion("other_length", "dev", -0.002, steps=15),
        motion("slow", "dev", -0.001),
        motion("fast", "dev", -0.003),
        motion("stationary", "dev", 0),
        motion("match", "dev", -0.002, dt=0.06),
    ]
    chosen = choose_mismatch(reference, donors, max_direction_cosine=0)
    assert chosen.trajectory is donors[7]
    assert chosen.candidate_index == 7
    assert chosen.speed_error_m_s == 0
    assert chosen.direction_cosine == pytest.approx(-1)
    assert choose_mismatch(reference, donors[:4], max_direction_cosine=0) is None
    assert choose_mismatch(donors[6], donors, max_direction_cosine=0) is None
