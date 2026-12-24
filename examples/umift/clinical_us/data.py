# SPDX-License-Identifier: OpenMDW-1.1
"""Read-only native windows from an explicitly selected ultrasound subset.

Keep the normal index, the row-to-ID mapping and all returned clinical arrays
inside the authorized environment. Selection IDs must be caller-assigned opaque
tokens. An index row identifies a take; patient grouping and split assignment
must be verified outside this module. Native takes are chosen by index row.
An anonymous derived root uses only take IDs and read-only array mappings.
"""

from __future__ import annotations

import json
import re
import zlib
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

HISTORY_FRAMES = 5
FUTURE_FRAMES = 16
WINDOW_FRAMES = HISTORY_FRAMES + FUTURE_FRAMES
ACTION_DIM = 10
# Numerical tolerance for SE(3) validation, including float32 input actions.
ROTATION_ATOL = 1e-6


class ClinicalDataError(ValueError):
    """An invalid selection, window or source format, without private paths."""


@dataclass(frozen=True)
class TakeSelection:
    """An opaque take ID and, for native access, a zero-based normal index row."""

    take_id: str
    row_index: int | None = None


@dataclass(frozen=True)
class WindowRef:
    """A window addressed by its opaque take ID and first history frame."""

    take_id: str
    start: int


@dataclass(frozen=True, eq=False)
class ActionStats:
    """Caller-fitted affine: normalize = (physical - center) / scale.

    Each scale must be positive. A scale of 1 permits a centered constant
    channel. The affine does not clip values.
    """

    center: np.ndarray
    scale: np.ndarray

    def __post_init__(self):
        for name in ("center", "scale"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if value.shape != (ACTION_DIM,) or not np.isfinite(value).all():
                raise ValueError("action statistics must contain ten finite values per field")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        if np.any(self.scale <= 0):
            raise ValueError("action scales must be positive")

    def normalize(self, physical_actions: np.ndarray) -> np.ndarray:
        return (physical_actions - self.center) / self.scale

    def denormalize(self, normalized_actions: np.ndarray) -> np.ndarray:
        return normalized_actions * self.scale + self.center


@dataclass(frozen=True, eq=False, repr=False)
class InferenceWindow:
    """Only five native images and the explicitly supplied control trajectory.

    History timestamps are in seconds relative to the current frame (last = 0).
    Future timing is given by the sixteen positive per-action intervals.
    """

    history: np.ndarray
    actions: np.ndarray
    physical_actions: np.ndarray
    history_elapsed_s: np.ndarray
    action_dt_s: np.ndarray


@dataclass(frozen=True, eq=False, repr=False)
class TrainingWindow:
    """An observed window with sixteen additional native supervision images."""

    history: np.ndarray
    future: np.ndarray
    actions: np.ndarray
    physical_actions: np.ndarray
    history_elapsed_s: np.ndarray
    action_dt_s: np.ndarray


@dataclass(frozen=True, eq=False, repr=False)
class WindowLabels:
    """Native-coordinate masks. Derived data can omit interpolation provenance."""

    nodule: np.ndarray
    nipple: np.ndarray
    nipple_interpolated: np.ndarray | None


@dataclass(frozen=True, eq=False, repr=False)
class ContinuousSegment:
    """A valid interval [first, stop) in one take; times start at zero."""

    take_id: str
    first: int
    stop: int
    take_count: int
    elapsed_s: np.ndarray
    physical_actions: np.ndarray


@dataclass(frozen=True)
class WindowCounts:
    """Exclusive rejection counts in image, pose, then timing priority."""

    candidates: int
    eligible: int
    invalid_image: int
    invalid_pose: int
    invalid_time: int


@dataclass(frozen=True, repr=False)
class _Take:
    count: int
    pixels: Path
    metadata: Path
    masks: Path | None = None
    mask_pattern: str | None = None


@dataclass(frozen=True, repr=False)
class _Timeline:
    time: np.ndarray
    image_ok: np.ndarray
    poses: np.ndarray | None
    pose_ok: np.ndarray | None
    offset: int
    compressed: bool


def _native_path(root: Path, relative: str, suffix: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or path.parts[:1] != ("samples",) or ".." in path.parts or path.suffix != suffix:
        raise ClinicalDataError("normal index contains an invalid source reference")
    resolved_relative = (root / path).resolve().relative_to(root)
    if resolved_relative.parts[:1] != ("samples",) or resolved_relative.suffix != suffix:
        raise ClinicalDataError("normal index contains an invalid source reference")
    return root / resolved_relative


def _read_selection(root: Path, selection: Iterable[TakeSelection]) -> dict[str, _Take]:
    selection = tuple(selection)
    ids = [entry.take_id for entry in selection]
    if not ids:
        raise ClinicalDataError("an explicit nonempty selection is required")
    if any(not isinstance(take_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", take_id) for take_id in ids):
        raise ClinicalDataError("a selection ID must be a caller-assigned opaque token")
    if len(set(ids)) != len(ids):
        raise ClinicalDataError("duplicate selection ID")
    if not (root / "index" / "sequences.jsonl").exists():
        return {take_id: _derived_take(root, take_id) for take_id in ids}
    return _read_native_selection(root, selection)


def _read_native_selection(root: Path, selection: tuple[TakeSelection, ...]) -> dict[str, _Take]:
    requested = {}
    for entry in selection:
        if type(entry.row_index) is not int or entry.row_index < 0:
            raise ClinicalDataError("a native selection row must be a nonnegative integer")
        if entry.row_index in requested:
            raise ClinicalDataError("duplicate selection row")
        requested[entry.row_index] = entry.take_id

    found = {}
    used_paths = set()
    try:
        with (root / "index" / "sequences.jsonl").open(encoding="utf-8") as index:
            for row_index, line in enumerate(index):
                if row_index not in requested:
                    continue
                row = json.loads(line)
                count = row["frames"]
                if row["excluded"] is not False or type(count) is not int or count <= 0:
                    raise ClinicalDataError("a selected row is excluded or has an invalid frame count")
                mha = _native_path(root, row["mha"], ".mha")
                metadata = _native_path(root, row["frames_npz"], ".npz")
                masks = _native_path(root, row["masks_zip"], ".zip")
                if used_paths.intersection((mha, metadata, masks)):
                    raise ClinicalDataError("selected rows share source files")
                used_paths.update((mha, metadata, masks))
                found[row_index] = _Take(count, mha, metadata, masks, row["mask_pattern"])
                if len(found) == len(requested):
                    break
    except ClinicalDataError:
        raise
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        raise ClinicalDataError("cannot read the selected normal index entries") from None

    if len(found) != len(requested):
        raise ClinicalDataError("a selection row is outside the normal index")
    return {take_id: found[row_index] for row_index, take_id in requested.items()}


def _local_child(directory: Path, name: str) -> Path:
    path = directory / name
    if path.resolve() != path:
        raise ClinicalDataError("a derived source reference must not be a symbolic link")
    return path


def _npy_header(stream) -> tuple[tuple[int, ...], np.dtype]:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ClinicalDataError("unsupported derived array header version")
    if fortran:
        raise ClinicalDataError("derived arrays must use C order")
    return shape, dtype


def _derived_take(root: Path, take_id: str) -> _Take:
    try:
        directory = _local_child(root, take_id)
        pixels = _local_child(directory, "frames.npy")
        metadata = _local_child(directory, "metadata.npz")
        with pixels.open("rb") as stream:
            shape, dtype = _npy_header(stream)
    except (OSError, ValueError, RuntimeError):
        raise ClinicalDataError("cannot read the selected derived take header") from None
    if len(shape) != 3 or min(shape) <= 0 or dtype != np.dtype(np.uint8):
        raise ClinicalDataError("derived images must be uint8 [frames, height, width]")
    return _Take(shape[0], pixels, metadata)


def _timeline(take: _Take, start: int, stop: int, *, with_poses: bool) -> _Timeline:
    span = slice(start, stop)
    try:
        with np.load(take.metadata, allow_pickle=False) as meta:
            if take.masks is None:
                frames = np.arange(start, stop)
                time = meta["time_s"][span]
                image_ok = np.ones(stop - start, dtype=bool)
                offset, compressed = 0, False
                present = meta["valid"][span] if with_poses else None
            else:
                frames = meta["frame"][span]
                time = meta["timestamp_s"][span]
                image_ok = meta["image_status"][span] == "OK"
                offset = int(meta["mha_payload_offset"])
                compressed = bool(meta["mha_compressed"])
                present = meta["pose_valid"][span] if with_poses else None
            poses = meta["tracker_from_plane_mm"][span] if with_poses else None
    except (OSError, KeyError, TypeError, ValueError, BadZipFile):
        raise ClinicalDataError("cannot read the selected take's timing metadata") from None

    if (
        not np.array_equal(frames, np.arange(start, stop))
        or time.shape != frames.shape
        or not np.issubdtype(time.dtype, np.floating)
        or image_ok.shape != frames.shape
        or (take.masks is not None and offset <= 0)
    ):
        raise ClinicalDataError("native timing metadata is not aligned with frame ordinals")
    pose_ok = None
    if poses is not None:
        if (
            poses.shape != (len(frames), 4, 4)
            or not np.issubdtype(poses.dtype, np.floating)
            or present.shape != frames.shape
            or present.dtype != np.bool_
        ):
            raise ClinicalDataError("native pose metadata has invalid shape or type")
        finite = present & np.isfinite(poses).all(axis=(-2, -1))
        pose_ok = finite.copy()
        pose_ok[finite] = _rigid_pose_mask(poses[finite])
    return _Timeline(time.astype(np.float64, copy=False), image_ok, poses, pose_ok, offset, compressed)


def _rigid_pose_mask(poses: np.ndarray) -> np.ndarray:
    rotation = poses[..., :3, :3]
    orthogonal = rotation.swapaxes(-1, -2) @ rotation
    return (
        np.isfinite(poses).all(axis=(-2, -1))
        & np.isclose(poses[..., 3, :], (0, 0, 0, 1), atol=ROTATION_ATOL, rtol=0).all(axis=-1)
        & np.isclose(orthogonal, np.eye(3), atol=ROTATION_ATOL, rtol=0).all(axis=(-2, -1))
        & np.isclose(np.linalg.det(rotation), 1, atol=ROTATION_ATOL, rtol=0)
    )


def _header_shape(stream, take: _Take, timeline: _Timeline) -> tuple[int, int]:
    fields = {}
    keys = (b"NDims", b"DimSize", b"ElementType", b"ElementNumberOfChannels", b"CompressedData")
    while stream.tell() < timeline.offset:
        line = stream.readline(timeline.offset - stream.tell())
        key, _, value = line.partition(b"=")
        key, value = key.strip(), value.strip()
        if key in keys:
            fields[key] = value
        if key == b"ElementDataFile" and value == b"LOCAL" and line.endswith(b"\n"):
            break
        if not line:
            raise ClinicalDataError("native image header ended unexpectedly")
    else:
        raise ClinicalDataError("native image header does not end at LOCAL")

    if (
        stream.tell() != timeline.offset
        or fields.get(b"NDims") != b"3"
        or fields.get(b"ElementType") != b"MET_UCHAR"
        or fields.get(b"ElementNumberOfChannels", b"1") != b"1"
        or fields.get(b"CompressedData", b"False") != (b"True" if timeline.compressed else b"False")
    ):
        raise ClinicalDataError("native image header is incompatible with the metadata")
    width, height, count = map(int, fields[b"DimSize"].split())
    if min(width, height) <= 0 or count != take.count:
        raise ClinicalDataError("native image shape or frame count does not match")
    return height, width


def _read_zlib_frames(stream, first_byte: int, stop_byte: int) -> bytearray:
    """Decode at most through the last requested byte of a single zlib stream."""
    decoder = zlib.decompressobj()
    result = bytearray()
    offset = 0
    pending = b""
    while offset < stop_byte:
        if not pending:
            pending = stream.read(256 * 1024)
            if not pending:
                break
        decoded = decoder.decompress(pending, min(stop_byte - offset, 1024 * 1024))
        pending = decoder.unconsumed_tail
        if offset + len(decoded) > first_byte:
            result.extend(decoded[max(0, first_byte - offset) :])
        offset += len(decoded)
        if decoder.eof:
            break
    return result


def _read_derived_array(path: Path, start: int, stop: int, dtypes: tuple, ndim: int) -> np.ndarray:
    with path.open("rb") as stream:
        shape, dtype = _npy_header(stream)
        if len(shape) != ndim or min(shape) <= 0 or dtype not in dtypes or not 0 <= start < stop <= shape[0]:
            raise ClinicalDataError("derived array type or extent is incompatible with the interval")
        frame_bytes = int(np.prod(shape[1:])) * dtype.itemsize
        return np.memmap(
            stream, mode="r", dtype=dtype, offset=stream.tell() + start * frame_bytes,
            shape=(stop - start, *shape[1:]),
        )


def _read_images(take: _Take, timeline: _Timeline, start: int, stop: int) -> np.ndarray:
    try:
        if take.masks is None:
            return _read_derived_array(take.pixels, start, stop, (np.dtype(np.uint8),), 3)
        with take.pixels.open("rb") as stream:
            height, width = _header_shape(stream, take, timeline)
            first_byte, stop_byte = start * height * width, stop * height * width
            if timeline.compressed:
                raw = _read_zlib_frames(stream, first_byte, stop_byte)
            else:
                stream.seek(timeline.offset + first_byte)
                raw = stream.read(stop_byte - first_byte)
    except ClinicalDataError:
        raise
    except (OSError, KeyError, ValueError, zlib.error):
        raise ClinicalDataError("cannot read native image data") from None
    if len(raw) != stop_byte - first_byte:
        raise ClinicalDataError("native image data ended before the requested interval")
    return np.frombuffer(raw, dtype=np.uint8).reshape(stop - start, height, width)


def _actions(poses: np.ndarray, next_poses: np.ndarray) -> np.ndarray:
    delta = np.linalg.solve(poses, next_poses)
    actions = np.zeros((len(poses), ACTION_DIM), dtype=np.float64)
    actions[:, :3] = delta[:, :3, 3] / 1000.0
    actions[:, 3:9] = delta[:, :3, :2].swapaxes(1, 2).reshape(-1, 6)
    return actions


def physical_action_matrices(actions: np.ndarray) -> np.ndarray:
    """Recover the SE(3) increments with translation in millimeters."""
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != ACTION_DIM or not np.isfinite(actions).all():
        raise ClinicalDataError("physical actions must have shape [steps, 10] and be finite")
    if np.any(actions[:, 9] != 0):
        raise ClinicalDataError("physical actions require zero in the reserved slot")
    delta = np.repeat(np.eye(4)[None], len(actions), axis=0)
    delta[:, :3, 3] = actions[:, :3] * 1000
    delta[:, :3, 0] = actions[:, 3:6]
    delta[:, :3, 1] = actions[:, 6:9]
    delta[:, :3, 2] = np.cross(actions[:, 3:6], actions[:, 6:9])
    if not _rigid_pose_mask(delta).all():
        raise ClinicalDataError("physical actions require valid rigid rotation columns")
    return delta


class ClinicalUSData:
    """Read only the explicit subset of the normal index, with no split inference."""

    def __init__(
        self,
        root: str | Path,
        selection: Iterable[TakeSelection],
        *,
        max_dt_s: float | None = None,
        action_stats: ActionStats | None = None,
    ):
        if max_dt_s is not None and (not np.isfinite(max_dt_s) or max_dt_s <= 0):
            raise ValueError("max_dt_s must be positive and finite")
        self._takes = _read_selection(Path(root).resolve(), selection)
        self._max_dt_s = max_dt_s
        self._action_stats = action_stats

    def _take(self, ref: WindowRef, length: int) -> _Take:
        take = self._takes.get(ref.take_id)
        if take is None:
            raise ClinicalDataError("window does not identify a selected take")
        if type(ref.start) is not int or not 0 <= ref.start <= take.count - length:
            raise ClinicalDataError("window crosses a take boundary")
        return take

    def _valid_dt(self, dt: np.ndarray) -> np.ndarray:
        valid = np.isfinite(dt) & (dt > 0)
        if self._max_dt_s is not None:
            valid &= dt <= self._max_dt_s
        return valid

    def _read_timeline(self, ref: WindowRef, length: int, *, with_poses: bool) -> tuple[_Take, _Timeline]:
        take = self._take(ref, length)
        timeline = _timeline(take, ref.start, ref.start + length, with_poses=with_poses)
        if not timeline.image_ok.all():
            raise ClinicalDataError("window includes an invalid image")
        if with_poses and not timeline.pose_ok.all():
            raise ClinicalDataError("window includes a tracking gap or a non-rigid pose")
        if not self._valid_dt(np.diff(timeline.time)).all():
            raise ClinicalDataError("window includes an invalid time interval")
        return take, timeline

    def _window_status(self, take: _Take) -> np.ndarray:
        if take.count < WINDOW_FRAMES:
            return np.empty(0, dtype=np.uint8)
        timeline = _timeline(take, 0, take.count, with_poses=True)
        adjacent_ok = self._valid_dt(np.diff(timeline.time))
        windows = np.lib.stride_tricks.sliding_window_view
        image_ok = windows(timeline.image_ok, WINDOW_FRAMES).all(axis=1)
        pose_ok = windows(timeline.pose_ok, WINDOW_FRAMES).all(axis=1)
        time_ok = windows(adjacent_ok, WINDOW_FRAMES - 1).all(axis=1)
        return np.select((~image_ok, ~pose_ok, ~time_ok), (1, 2, 3), default=0)

    def iter_windows(self) -> Iterator[WindowRef]:
        """Yield all eligible starts within each selected take in supplied order."""
        for take_id, take in self._takes.items():
            for start in np.flatnonzero(self._window_status(take) == 0):
                yield WindowRef(take_id, int(start))

    def iter_segments(self, take_id: str) -> Iterator[ContinuousSegment]:
        """Yield runs linked by valid native image, tracking and timing edges."""
        take = self._take(WindowRef(take_id, 0), 1)
        timeline = _timeline(take, 0, take.count, with_poses=True)
        valid = timeline.pose_ok & timeline.image_ok & np.isfinite(timeline.time)
        edges = valid[:-1] & valid[1:] & self._valid_dt(np.diff(timeline.time))
        starts = np.flatnonzero(valid & ~np.r_[False, edges])
        stops = np.flatnonzero(valid & ~np.r_[edges, False]) + 1
        for first, stop in zip(starts, stops, strict=True):
            times = timeline.time[first:stop]
            poses = timeline.poses[first:stop]
            yield ContinuousSegment(
                take_id, int(first), int(stop), take.count,
                times - times[0], _actions(poses[:-1], poses[1:]),
            )

    def read_history(self, ref: WindowRef, length: int = HISTORY_FRAMES) -> tuple[np.ndarray, np.ndarray]:
        """Read at most five observed frames and their time relative to the last."""
        if type(length) is not int or not 1 <= length <= HISTORY_FRAMES:
            raise ClinicalDataError("history length must be one through five")
        take, timeline = self._read_timeline(ref, length, with_poses=False)
        if not np.isfinite(timeline.time).all():
            raise ClinicalDataError("history includes an invalid timestamp")
        return _read_images(take, timeline, ref.start, ref.start + length), timeline.time - timeline.time[-1]

    def window_counts(self) -> WindowCounts:
        """Aggregate only counts across the explicitly selected takes."""
        counts = Counter()
        for take in self._takes.values():
            counts.update(self._window_status(take).tolist())
        return WindowCounts(sum(counts.values()), counts[0], counts[1], counts[2], counts[3])

    def iter_action_pairs(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield batches of unique adjacent physical actions and dt, one per take.

        For fitting statistics the caller must give this reader only confirmed
        training takes. Each eligible pair contributes once regardless of how
        many overlapping windows include it. There is no image or label decode.
        """
        for take in self._takes.values():
            timeline = _timeline(take, 0, take.count, with_poses=True)
            dt = np.diff(timeline.time)
            frame_ok = timeline.pose_ok & timeline.image_ok
            valid = self._valid_dt(dt) & frame_ok[:-1] & frame_ok[1:]
            yield _actions(timeline.poses[:-1][valid], timeline.poses[1:][valid]), dt[valid]

    @staticmethod
    def _recorded_trajectory(timeline: _Timeline) -> tuple[np.ndarray, np.ndarray]:
        current = HISTORY_FRAMES - 1
        poses = timeline.poses[current:]
        return _actions(poses[:-1], poses[1:]), np.diff(timeline.time[current:])

    def read_recorded_trajectory(self, ref: WindowRef) -> tuple[np.ndarray, np.ndarray]:
        """Explicit offline trajectory control from the recorded future poses."""
        _, timeline = self._read_timeline(ref, WINDOW_FRAMES, with_poses=True)
        return self._recorded_trajectory(timeline)

    def normalize_actions(self, physical_actions: np.ndarray) -> np.ndarray:
        """Apply the configured action affine and return float32 model inputs."""
        physical_action_matrices(physical_actions)
        if self._action_stats is not None:
            physical_actions = self._action_stats.normalize(physical_actions)
        actions = physical_actions.astype(np.float32)
        if not np.isfinite(actions).all():
            raise ClinicalDataError("action affine exceeds the finite float32 range")
        return actions

    def read_training(self, ref: WindowRef) -> TrainingWindow:
        """Return the full legal supervised window in native grayscale."""
        take, timeline = self._read_timeline(ref, WINDOW_FRAMES, with_poses=True)
        physical, dt = self._recorded_trajectory(timeline)
        images = _read_images(take, timeline, ref.start, ref.start + WINDOW_FRAMES)
        history_time = timeline.time[:HISTORY_FRAMES]
        return TrainingWindow(
            images[:HISTORY_FRAMES], images[HISTORY_FRAMES:], self.normalize_actions(physical), physical,
            history_time - history_time[-1], dt,
        )

    def read_inference(
        self, ref: WindowRef, *, physical_actions: np.ndarray, action_dt_s: np.ndarray
    ) -> InferenceWindow:
        """Decode history only. All future control must be supplied separately."""
        physical = np.array(physical_actions, dtype=np.float64, copy=True)
        dt = np.array(action_dt_s, dtype=np.float64, copy=True)
        if physical.shape != (FUTURE_FRAMES, ACTION_DIM) or dt.shape != (FUTURE_FRAMES,):
            raise ClinicalDataError("inference requires sixteen physical actions and time intervals")
        if not self._valid_dt(dt).all():
            raise ClinicalDataError("inference controls include an invalid time interval")
        actions = self.normalize_actions(physical)
        history, history_time = self.read_history(ref)
        return InferenceWindow(history, actions, physical, history_time, dt)

    def read_labels(self, ref: WindowRef) -> WindowLabels:
        """Read audited evaluation labels separately from model inputs."""
        take, timeline = self._read_timeline(ref, WINDOW_FRAMES, with_poses=True)
        try:
            if take.masks is None:
                return _read_derived_labels(take, ref.start)
            with take.pixels.open("rb") as stream:
                height, width = _header_shape(stream, take, timeline)
            return _read_labels(take, ref.start, height, width)
        except ClinicalDataError:
            raise
        except (OSError, KeyError, TypeError, ValueError, BadZipFile, RuntimeError, SyntaxError, IndexError):
            raise ClinicalDataError("cannot read the selected take's audited labels") from None


def _read_labels(take: _Take, start: int, height: int, width: int) -> WindowLabels:
    span = slice(start, start + WINDOW_FRAMES)
    with np.load(take.metadata, allow_pickle=False) as meta:
        for field in ("nodule_label_valid", "nipple_label_valid"):
            valid = meta[field][span]
            if valid.shape != (WINDOW_FRAMES,) or valid.dtype != np.bool_ or not valid.all():
                raise ClinicalDataError("window includes an unaudited label")
        areas = meta["nodule_area_px"][span]
        bounds = meta["nodule_bounds_xyxy_exclusive"][span]
        has_nipple = meta["nipple_present"][span]
        boxes = meta["nipple_box_xywh"][span]
        interpolated = meta["nipple_interpolated"][span]
    if (
        areas.shape != (WINDOW_FRAMES,)
        or bounds.shape != (WINDOW_FRAMES, 4)
        or has_nipple.shape != (WINDOW_FRAMES,)
        or boxes.shape != (WINDOW_FRAMES, 4)
        or interpolated.shape != (WINDOW_FRAMES,)
        or has_nipple.dtype != np.bool_
        or interpolated.dtype != np.bool_
    ):
        raise ClinicalDataError("audited label metadata is not aligned with frame ordinals")
    nodule = np.empty((WINDOW_FRAMES, height, width), dtype=bool)
    nipple = np.zeros_like(nodule)
    with ZipFile(take.masks) as masks:
        for i in range(WINDOW_FRAMES):
            with masks.open(take.mask_pattern.format(frame=start + i)) as member, Image.open(member) as png:
                if png.format != "PNG" or png.mode != "L" or png.size != (width, height):
                    raise ClinicalDataError("nodule mask is incompatible with the native image")
                pixels = np.array(png)
            if np.any((pixels != 0) & (pixels != 255)):
                raise ClinicalDataError("nodule mask must have binary pixels")
            nodule[i] = pixels == 255
            rows, cols = np.nonzero(nodule[i])
            actual = (cols.min(), rows.min(), cols.max() + 1, rows.max() + 1) if rows.size else (-1,) * 4
            if rows.size != areas[i] or not np.array_equal(actual, bounds[i]):
                raise ClinicalDataError("nodule mask area or bounds do not match its native frame")
            if has_nipple[i]:
                x, y, w, h = boxes[i]
                if not (np.isfinite(boxes[i]).all() and 0 <= x < x + w <= width and 0 <= y < y + h <= height):
                    raise ClinicalDataError("nipple box is outside the native image")
                left, top = np.floor((x, y)).astype(int)
                right, bottom = np.ceil((x + w, y + h)).astype(int)
                nipple[i, top:bottom, left:right] = True
    return WindowLabels(nodule, nipple, interpolated & has_nipple)


def _read_derived_labels(take: _Take, start: int) -> WindowLabels:
    directory = take.pixels.parent
    stop = start + WINDOW_FRAMES
    with take.pixels.open("rb") as stream:
        image_shape, _ = _npy_header(stream)
    # Evaluation-only sidecars avoid exporting masks for every unscored frame.
    selected = _local_child(directory, f"roi_{start}.npz")
    if selected.is_file():
        with np.load(selected, allow_pickle=False) as archive:
            if int(archive["start"]) != start or archive["take_id"].item() != directory.name:
                raise ClinicalDataError("derived ROI window mismatch")
            nodule, nipple, flags = (archive[key] for key in ("nodule", "nipple", "nipple_interpolated"))
        target = (WINDOW_FRAMES, *image_shape[1:])
        if any(a.shape != target or a.dtype != np.bool_ for a in (nodule, nipple)):
            raise ClinicalDataError("invalid derived ROI geometry")
        if flags.shape != (WINDOW_FRAMES,) or flags.dtype != np.bool_ or np.any(flags & ~nipple.any(axis=(1, 2))):
            raise ClinicalDataError("invalid interpolation flags")
        return WindowLabels(nodule, nipple, flags)
    dtypes = (np.dtype(np.bool_), np.dtype(np.uint8))
    masks = []
    for name in ("nodule.npy", "nipple.npy"):
        labels = _read_derived_array(_local_child(directory, name), start, stop, dtypes, 3)
        if labels.shape[1:] != image_shape[1:] or not np.isin(labels, (0, 1, 255)).all():
            raise ClinicalDataError("derived labels must be binary masks aligned to native image coordinates")
        masks.append(labels.astype(bool))
    interpolated_path = _local_child(directory, "nipple_interpolated.npy")
    interpolated = None
    if interpolated_path.exists():
        values = _read_derived_array(interpolated_path, start, stop, (np.dtype(np.bool_),), 1)
        interpolated = values & masks[1].any(axis=(1, 2))
    return WindowLabels(*masks, interpolated)
