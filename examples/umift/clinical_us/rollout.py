# SPDX-License-Identifier: OpenMDW-1.1
"""Clinical FD short-window motion controls and causal long-window rollout."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from examples.umift.clinical_us.data import (
    ACTION_DIM,
    FUTURE_FRAMES,
    HISTORY_FRAMES,
    ClinicalUSData,
    ContinuousSegment,
    InferenceWindow,
    WindowRef,
    physical_action_matrices,
)

STATIC_ACTION = (0, 0, 0, 1, 0, 0, 0, 1, 0, 0)


@dataclass(frozen=True, eq=False, repr=False)
class MotionTrajectory:
    """A legal control trajectory tied to an externally verified subject and split."""

    subject_id: str
    split: str
    physical_actions: np.ndarray
    action_dt_s: np.ndarray


@dataclass(frozen=True, eq=False, repr=False)
class MismatchMatch:
    trajectory: MotionTrajectory
    candidate_index: int
    speed_error_m_s: float
    direction_cosine: float


def static_actions(steps: int) -> np.ndarray:
    """Encode zero translation and identity rotation in physical action space."""
    if type(steps) is not int or steps < 0:
        raise ValueError("static action count must be a nonnegative integer")
    return np.repeat(np.asarray(STATIC_ACTION, dtype=np.float64)[None], steps, axis=0)


def _trajectory_times(trajectory: MotionTrajectory) -> np.ndarray:
    if not trajectory.subject_id or not trajectory.split:
        raise ValueError("motion matching requires patients and split provenance")
    dt = np.asarray(trajectory.action_dt_s, dtype=np.float64)
    if dt.ndim != 1 or len(dt) != len(trajectory.physical_actions) or not np.isfinite(dt).all() or np.any(dt <= 0):
        raise ValueError("a motion trajectory requires a positive duration for each step")
    return dt


def _velocity_profile(physical_actions: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """Express local step translations in that trajectory's initial plane."""
    rotations = physical_action_matrices(physical_actions)[:, :3, :3]
    orientation = np.eye(3)
    velocity = np.empty((len(dt), 3), dtype=np.float64)
    for i, rotation in enumerate(rotations):
        velocity[i] = orientation @ physical_actions[i, :3] / dt[i]
        orientation = orientation @ rotation
    return velocity


def choose_mismatch(
    reference: MotionTrajectory,
    candidates: Iterable[MotionTrajectory],
    *,
    max_direction_cosine: float,
) -> MismatchMatch | None:
    """Find an equal-length cross-subject motion in the same evaluation split.

    Compare velocity profiles on the reference time intervals, as the donor
    actions will be replayed on that fixed timeline. Choose minimal mean
    absolute speed-profile distance among candidates below the configured
    direction cosine. Lower cosine breaks speed ties, then input order wins.
    A trajectory with zero translation has no defined direction.
    """
    if not np.isfinite(max_direction_cosine) or not -1 <= max_direction_cosine < 1:
        raise ValueError("max_direction_cosine must be in [-1, 1)")
    ref_dt = _trajectory_times(reference)
    ref_velocity = _velocity_profile(np.asarray(reference.physical_actions), ref_dt)
    ref_norm = np.linalg.norm(ref_velocity)
    if ref_norm == 0:
        return None
    ref_speed = np.linalg.norm(ref_velocity, axis=1)
    best = None
    for i, donor in enumerate(candidates):
        if donor.split != reference.split or donor.subject_id == reference.subject_id:
            continue
        donor_dt = _trajectory_times(donor)
        if len(donor_dt) != len(ref_dt):
            continue
        velocity = _velocity_profile(np.asarray(donor.physical_actions), ref_dt)
        norm = np.linalg.norm(velocity)
        if norm == 0:
            continue
        cosine = float(np.clip(np.sum(velocity * ref_velocity) / (ref_norm * norm), -1, 1))
        if cosine > max_direction_cosine:
            continue
        speed_error = float(np.mean(np.abs(np.linalg.norm(velocity, axis=1) - ref_speed)))
        if best is None or (speed_error, cosine) < (best.speed_error_m_s, best.direction_cosine):
            best = MismatchMatch(donor, i, speed_error, cosine)
    return best


@dataclass(frozen=True, eq=False, repr=False)
class RolloutBlock:
    """Block index plus a fixed-length array of native target frame ordinals."""

    index: int
    target_frames: np.ndarray

    @property
    def valid_targets(self) -> np.ndarray:
        return self.target_frames >= 0


@dataclass(frozen=True, eq=False, repr=False)
class RolloutResult:
    video: np.ndarray
    frame_indices: np.ndarray
    elapsed_s: np.ndarray
    initial_padding: int
    expected_targets: int
    expected_blocks: int
    completed_blocks: int
    tail_targets: int
    take_count: int
    planned_duration_s: float
    failed_block: int | None
    failure: str | None

    @property
    def covered_targets(self) -> int:
        return len(self.video) - 1

    @property
    def forecast_coverage(self) -> float | None:
        if self.expected_targets == 0:
            return None
        return self.covered_targets / self.expected_targets

    @property
    def take_coverage(self) -> float:
        return len(self.video) / self.take_count

    @property
    def covered_tail_targets(self) -> int:
        return self.tail_targets if self.covered_targets == self.expected_targets else 0

    @property
    def covered_duration_s(self) -> float:
        return float(self.elapsed_s[-1])


def rollout_start(segment: ContinuousSegment, percent: int) -> int:
    """Return the native start ordinal under half-up rounding within a segment."""
    if type(percent) is not int or percent not in (0, 33, 67):
        raise ValueError("rollout starts must be 0, 33 or 67 percent")
    if not 0 <= segment.first < segment.stop <= segment.take_count:
        raise ValueError("rollout requires a nonempty interval inside its take")
    return segment.first + (percent * (segment.stop - segment.first - 1) + 50) // 100


def run_rollout(
    source: ClinicalUSData,
    segment: ContinuousSegment,
    *,
    percent: int,
    generate: Callable[[InferenceWindow, RolloutBlock], np.ndarray],
    pad_dt_s: float,
    physical_actions: np.ndarray | None = None,
) -> RolloutResult:
    """Forecast one branch from an explicit legal segment and fixed start.

    The optional replacement trajectory covers only the suffix after the selected
    start. The reference timing stays fixed. The generator receives no future
    images and returns sixteen uint8 images in the same native coordinates.
    """
    current = rollout_start(segment, percent)
    local_current = current - segment.first
    segment_size = segment.stop - segment.first
    if (
        segment.elapsed_s.shape != (segment_size,)
        or segment.physical_actions.shape != (segment_size - 1, ACTION_DIM)
        or not np.isfinite(segment.elapsed_s).all()
        or np.any(np.diff(segment.elapsed_s) <= 0)
    ):
        raise ValueError("segment actions or times do not align to its native frame interval")
    if not np.isfinite(pad_dt_s) or pad_dt_s <= 0:
        raise ValueError("synthetic tail intervals require a positive duration")

    expected = segment.stop - current - 1
    times = segment.elapsed_s[local_current:] - segment.elapsed_s[local_current]
    selected = segment.physical_actions[local_current:] if physical_actions is None else np.asarray(physical_actions)
    if selected.shape != (expected, ACTION_DIM):
        raise ValueError("replacement motion must match the number of forecast targets")
    physical_action_matrices(selected)

    first = max(segment.first, current - HISTORY_FRAMES + 1)
    real_history, time = source.read_history(WindowRef(segment.take_id, first), current - first + 1)
    padding = HISTORY_FRAMES - len(real_history)
    history = np.concatenate((np.repeat(real_history[:1], padding, axis=0), real_history))
    history_time = np.r_[np.repeat(time[0], padding), time]
    output = np.empty((expected + 1, *history.shape[1:]), dtype=np.uint8)
    output[0] = history[-1]
    covered = 0
    expected_blocks = (expected + FUTURE_FRAMES - 1) // FUTURE_FRAMES
    completed = 0
    failed_block, failure = None, None
    for index, offset in enumerate(range(0, expected, FUTURE_FRAMES)):
        n = min(expected - offset, FUTURE_FRAMES)
        missing = FUTURE_FRAMES - n
        actions = np.concatenate((selected[offset : offset + n], static_actions(missing)))
        dt = np.r_[np.diff(times[offset : offset + n + 1]), np.full(missing, pad_dt_s)]
        targets = np.r_[np.arange(current + offset + 1, current + offset + n + 1), np.full(missing, -1)]
        block = RolloutBlock(index, targets)
        controls = InferenceWindow(history.copy(), source.normalize_actions(actions), actions, history_time.copy(), dt)
        try:
            generated = np.asarray(generate(controls, block))
        except RuntimeError:
            failed_block, failure = index, "generator_runtime_error"
            break
        if generated.shape != (FUTURE_FRAMES, *history.shape[1:]) or generated.dtype != np.uint8:
            failed_block, failure = index, "invalid_generated_video"
            break

        output[covered + 1 : covered + n + 1] = generated[:n]
        covered += n
        completed += 1
        if missing == 0:
            history = generated[-HISTORY_FRAMES:].copy()
            next_history_times = times[offset + 1 : offset + n + 1][-HISTORY_FRAMES:]
            history_time = next_history_times - next_history_times[-1]

    video = output if covered == expected else output[:covered + 1].copy()
    return RolloutResult(
        video, np.arange(current, current + len(video)), times[:len(video)].copy(),
        padding, expected, expected_blocks, completed, expected % FUTURE_FRAMES,
        segment.take_count, float(times[-1]), failed_block, failure,
    )
