# SPDX-License-Identifier: OpenMDW-1.1
"""Synthetic source-format and causal-boundary tests with no clinical inputs."""

import io
import json
import zlib
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from examples.umift.clinical_us.data import (
    ActionStats,
    ClinicalDataError,
    ClinicalUSData,
    TakeSelection,
    WindowCounts,
    WindowRef,
    physical_action_matrices,
)

H, W = 6, 8
STATIC = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=np.float64)


def _synthetic(count=25):
    frames = np.broadcast_to(np.arange(count, dtype=np.uint8)[:, None, None], (count, H, W)).copy()
    time = np.r_[0.0, np.cumsum(np.resize([0.032, 0.068], count - 1))]
    return frames, time, np.repeat(np.eye(4)[None], count, axis=0), np.ones(count, dtype=bool)


def _mha_bytes(frames, compressed, *, history_only=False):
    header = (
        "NDims = 3\n"
        f"CompressedData = {compressed}\n"
        f"DimSize = {W} {H} {len(frames)}\n"
        "ElementNumberOfChannels = 1\n"
        "ElementType = MET_UCHAR\n"
        "ElementDataFile = LOCAL\n"
    ).encode()
    pixels = frames[:5] if history_only else frames
    if compressed:
        if history_only:
            stream = zlib.compressobj()
            return header, stream.compress(pixels.tobytes()) + stream.flush(zlib.Z_SYNC_FLUSH)
        return header, zlib.compress(pixels.tobytes())
    return header, pixels.tobytes()


def _raw_take(root, row_no, frames, time, poses, valid, *, compressed=False, image_ok=None):
    folder = root / "samples" / f"take{row_no}"
    folder.mkdir(parents=True)
    video = folder / "frames.mha"
    sidecar = folder / "frames.npz"
    masks = folder / "masks.zip"
    header, payload = _mha_bytes(frames, compressed)
    video.write_bytes(header + payload)
    n = len(frames)
    present = np.arange(n) == 5
    bounds = np.full((n, 4), -1)
    bounds[present] = [1, 2, 3, 4]
    boxes = np.full((n, 4), -1.0)
    boxes[present] = [2.25, 1.5, 1.5, 1.5]
    np.savez(
        sidecar,
        frame=np.arange(n),
        timestamp_s=time,
        image_status=np.full(n, "OK") if image_ok is None else np.where(image_ok, "OK", "INVALID"),
        tracker_from_plane_mm=poses,
        pose_valid=valid,
        mha_payload_offset=len(header),
        mha_compressed=compressed,
        nodule_label_valid=np.ones(n, dtype=bool),
        nodule_area_px=4 * present,
        nodule_bounds_xyxy_exclusive=bounds,
        nipple_label_valid=np.ones(n, dtype=bool),
        nipple_present=present,
        nipple_box_xywh=boxes,
        nipple_interpolated=present,
    )
    _mask_zip(masks, n)
    return {
        "frames": n,
        "excluded": False,
        "mha": str(video.relative_to(root)),
        "frames_npz": str(sidecar.relative_to(root)),
        "masks_zip": str(masks.relative_to(root)),
        "mask_pattern": "mask_{frame:06d}.png",
    }


def _mask_zip(path, count, *, annotated_frame=5):
    with ZipFile(path, "w") as masks:
        for i in range(count):
            pixels = np.zeros((H, W), dtype=np.uint8)
            if i == annotated_frame:
                pixels[2:4, 1:3] = 255
            buffer = io.BytesIO()
            Image.fromarray(pixels).save(buffer, format="PNG")
            masks.writestr(f"mask_{i:06d}.png", buffer.getvalue())


def _raw_index(root, *rows):
    (root / "index").mkdir()
    (root / "index" / "sequences.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def _derived_take(root, take_id="u1", *, n=25):
    folder = root / take_id
    folder.mkdir()
    frames, time, poses, valid = _synthetic(n)
    np.save(folder / "frames.npy", frames)
    np.savez(folder / "metadata.npz", time_s=time, tracker_from_plane_mm=poses, valid=valid)
    return folder, frames


@pytest.mark.parametrize("compressed", (False, True))
def test_native_pixels_actions_and_time(tmp_path, compressed):
    frames, time, poses, valid = _synthetic()
    z90 = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    z180 = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]]
    poses[:6, :3, :3] = z90
    poses[6:8, :3, :3] = z180
    poses[8:, :3, :3] = z90
    poses[6:8, 1, 3] = 2
    row = _raw_take(tmp_path, 0, frames, time, poses, valid, compressed=compressed)
    _raw_index(tmp_path, row)
    center = 0.5 * STATIC
    stats = ActionStats(center, np.arange(1, 11))
    reader = ClinicalUSData(tmp_path, [TakeSelection("u1", 0)], action_stats=stats)
    ref = WindowRef("u1", 1)
    sample = reader.read_training(ref)
    np.testing.assert_array_equal(sample.history, frames[1:6])
    np.testing.assert_array_equal(sample.future, frames[6:22])
    np.testing.assert_allclose(sample.history_elapsed_s, time[1:6] - time[5])
    recorded, dt = reader.read_recorded_trajectory(ref)
    np.testing.assert_allclose(dt, np.diff(time[5:22]))
    np.testing.assert_allclose(dt.sum(), time[21] - time[5])
    np.testing.assert_array_equal(sample.action_dt_s, dt)
    np.testing.assert_array_equal(sample.physical_actions, recorded)
    np.testing.assert_allclose(recorded[0], [0.002, 0, 0, 0, 1, 0, -1, 0, 0, 0])
    np.testing.assert_array_equal(recorded[1], STATIC)
    restored = physical_action_matrices(recorded)
    np.testing.assert_allclose(poses[5:21] @ restored, poses[6:22])
    chain = poses[5]
    for delta in restored:
        chain = chain @ delta
    np.testing.assert_allclose(chain, poses[21])
    np.testing.assert_allclose(stats.denormalize(sample.actions), recorded, atol=1e-8)
    pairs, pair_dt = next(reader.iter_action_pairs())
    assert len(pairs) == len(frames) - 1
    np.testing.assert_allclose(pair_dt, np.diff(time))
    np.testing.assert_allclose(pairs[5:21], recorded)
    assert sample.actions.dtype == np.float32
    wrong_motion = np.repeat(STATIC[None], 16, axis=0)
    result = reader.read_inference(ref, physical_actions=wrong_motion, action_dt_s=dt)
    np.testing.assert_array_equal(result.history, sample.history)
    assert not np.array_equal(result.actions, sample.actions)
    np.testing.assert_allclose(stats.denormalize(result.actions), wrong_motion, atol=1e-8)


def test_eligibility_boundaries_and_unique_adjacent_pairs(tmp_path):
    first = _synthetic(46)
    first[3][24] = False
    first[2][24] = np.nan
    second = _synthetic(23)
    second[1][7:] += 0.2
    third = _synthetic(20)
    fourth = _synthetic(21)
    fourth[2][6, 0, 0] = 2.0
    fifth = _synthetic(21)
    image_ok = np.ones(21, dtype=bool)
    image_ok[3] = False
    rows = [_raw_take(tmp_path, i, *take) for i, take in enumerate((first, second, third, fourth))]
    rows.append(_raw_take(tmp_path, 4, *fifth, image_ok=image_ok))
    _raw_index(tmp_path, *rows)
    selections = [TakeSelection(f"u{i}", i) for i in range(len(rows))]
    reader = ClinicalUSData(tmp_path, selections, max_dt_s=0.10)
    refs = [WindowRef("u0", start) for start in (0, 1, 2, 3, 25)]
    assert list(reader.iter_windows()) == refs
    assert reader.window_counts() == WindowCounts(31, 5, 1, 22, 3)
    assert [len(actions) for actions, _ in reader.iter_action_pairs()] == [43, 21, 19, 18, 18]
    for bad in (WindowRef("u0", -1), WindowRef("u0", 26), WindowRef("u2", 0), WindowRef("unknown", 0)):
        with pytest.raises(ClinicalDataError, match="boundary|selected"):
            reader.read_training(bad)
    with pytest.raises(ClinicalDataError, match="tracking gap"):
        reader.read_training(WindowRef("u0", 4))
    with pytest.raises(ClinicalDataError, match="time interval"):
        reader.read_training(WindowRef("u1", 0))
    with pytest.raises(ClinicalDataError, match="invalid image"):
        reader.read_training(WindowRef("u4", 0))
    assert WindowRef("u1", 0) in ClinicalUSData(tmp_path, selections).iter_windows()


@pytest.mark.parametrize("compressed", (False, True))
def test_inference_uses_no_future_pixels_or_pose_metadata(tmp_path, compressed):
    frames, time, poses, valid = _synthetic()
    row = _raw_take(tmp_path, 0, frames, time, poses, valid, compressed=compressed)
    _raw_index(tmp_path, row)
    reader = ClinicalUSData(tmp_path, [TakeSelection("u1", 0)])
    ref = WindowRef("u1", 0)
    actions, dt = reader.read_recorded_trajectory(ref)
    before = reader.read_inference(ref, physical_actions=actions, action_dt_s=dt)
    changed = frames.copy()
    changed[5:] = 222
    header, payload = _mha_bytes(changed, compressed)
    (tmp_path / row["mha"]).write_bytes(header + payload)
    np.testing.assert_array_equal(reader.read_training(ref).future, changed[5:21])
    after = reader.read_inference(ref, physical_actions=actions, action_dt_s=dt)
    np.testing.assert_array_equal(before.history, after.history)
    np.testing.assert_array_equal(before.actions, after.actions)
    np.testing.assert_array_equal(before.history_elapsed_s, after.history_elapsed_s)
    assert not hasattr(after, "future")

    header, payload = _mha_bytes(frames, compressed, history_only=True)
    (tmp_path / row["mha"]).write_bytes(header + payload)
    with pytest.raises(ClinicalDataError, match="ended before"):
        reader.read_training(ref)
    np.savez(
        tmp_path / row["frames_npz"],
        frame=np.arange(5),
        timestamp_s=time[:5],
        image_status=np.full(5, "OK"),
        mha_payload_offset=len(header),
        mha_compressed=compressed,
    )
    after_removal = reader.read_inference(ref, physical_actions=actions, action_dt_s=dt)
    np.testing.assert_array_equal(before.history, after_removal.history)
    np.testing.assert_array_equal(before.actions, after_removal.actions)
    with pytest.raises(ClinicalDataError, match="timing metadata"):
        reader.read_recorded_trajectory(ref)


def test_inference_rejects_invalid_controls(tmp_path):
    _, frames = _derived_take(tmp_path)
    reader = ClinicalUSData(tmp_path, [TakeSelection("u1")])
    ref = WindowRef("u1", len(frames) - 5)
    actions = np.repeat(STATIC[None], 16, axis=0)
    dt = np.full(16, 0.05)
    sample = reader.read_inference(ref, physical_actions=actions, action_dt_s=dt)
    np.testing.assert_array_equal(sample.history, frames[-5:])
    with pytest.raises(ClinicalDataError, match="boundary"):
        reader.read_training(ref)
    with pytest.raises(ClinicalDataError, match="sixteen"):
        reader.read_inference(ref, physical_actions=actions[:15], action_dt_s=dt)
    with pytest.raises(ClinicalDataError, match="invalid time"):
        reader.read_inference(ref, physical_actions=actions, action_dt_s=-dt)
    actions[0, 3] = 0
    with pytest.raises(ClinicalDataError, match="rotation columns"):
        reader.read_inference(ref, physical_actions=actions, action_dt_s=dt)
    actions[0, 9] = 1
    with pytest.raises(ClinicalDataError, match="reserved slot"):
        reader.read_inference(ref, physical_actions=actions, action_dt_s=dt)


def test_native_labels_detect_one_frame_shift_and_missing_archive(tmp_path):
    row = _raw_take(tmp_path, 0, *_synthetic())
    _raw_index(tmp_path, row)
    reader = ClinicalUSData(tmp_path, [TakeSelection("u1", 0)])
    ref = WindowRef("u1", 1)
    labels = reader.read_labels(ref)
    assert labels.nodule.dtype == labels.nipple.dtype == np.bool_
    assert labels.nodule.shape == labels.nipple.shape == (21, H, W)
    assert np.flatnonzero(labels.nodule.any(axis=(1, 2))).tolist() == [4]
    assert np.flatnonzero(labels.nipple.any(axis=(1, 2))).tolist() == [4]
    assert np.flatnonzero(labels.nipple_interpolated).tolist() == [4]
    assert labels.nodule[4, 2:4, 1:3].all()
    assert labels.nipple[4, 1:3, 2:4].all()
    _mask_zip(tmp_path / row["masks_zip"], row["frames"], annotated_frame=6)
    with pytest.raises(ClinicalDataError, match="area or bounds"):
        reader.read_labels(ref)
    (tmp_path / row["masks_zip"]).unlink()
    reader.read_training(ref)
    with pytest.raises(ClinicalDataError, match="audited labels"):
        reader.read_labels(ref)


def test_selection_is_explicit_normal_and_redacts_error_paths(tmp_path):
    row = _raw_take(tmp_path, 0, *_synthetic())
    excluded = {**row, "excluded": True}
    redirected = {**row, "mha": "samples/PRIVATE/../../outside.mha"}
    unreadable = {**row, "frames_npz": "samples/PRIVATE/frames.npz"}
    _raw_index(tmp_path, row, excluded, redirected, unreadable)
    with pytest.raises(ClinicalDataError, match="explicit"):
        ClinicalUSData(tmp_path, [])
    with pytest.raises(ClinicalDataError, match="nonnegative"):
        ClinicalUSData(tmp_path, [TakeSelection("u1")])
    with pytest.raises(ClinicalDataError, match="excluded"):
        ClinicalUSData(tmp_path, [TakeSelection("u1", 1)])
    with pytest.raises(ClinicalDataError, match="invalid source reference"):
        ClinicalUSData(tmp_path, [TakeSelection("u1", 2)])
    with pytest.raises(ClinicalDataError, match="duplicate selection row"):
        ClinicalUSData(tmp_path, [TakeSelection("u1", 0), TakeSelection("u2", 0)])
    with pytest.raises(ClinicalDataError, match="outside the normal index"):
        ClinicalUSData(tmp_path, [TakeSelection("u1", 4)])
    reader = ClinicalUSData(tmp_path, [TakeSelection("u1", 3)])
    with pytest.raises(ClinicalDataError, match="timing metadata") as exc:
        reader.read_training(WindowRef("u1", 0))
    assert "PRIVATE" not in str(exc.value)


def test_derived_memmap_and_optional_audited_labels(tmp_path):
    folder, frames = _derived_take(tmp_path)
    reader = ClinicalUSData(tmp_path, [TakeSelection("u1")])
    ref = WindowRef("u1", 0)
    sample = reader.read_training(ref)
    assert isinstance(sample.history, np.memmap)
    assert not sample.history.flags.writeable
    np.testing.assert_array_equal(sample.history, frames[:5])
    np.testing.assert_array_equal(sample.future, frames[5:21])
    with pytest.raises(ClinicalDataError, match="audited labels"):
        reader.read_labels(ref)
    mask = np.zeros_like(frames)
    mask[9, 2:4, 3:5] = 255
    np.save(folder / "nodule.npy", mask)
    np.save(folder / "nipple.npy", mask.astype(bool))
    labels = reader.read_labels(ref)
    np.testing.assert_array_equal(labels.nodule, mask[:21].astype(bool))
    assert labels.nipple_interpolated is None
    flags = np.ones(len(frames), dtype=bool)
    np.save(folder / "nipple_interpolated.npy", flags)
    assert np.flatnonzero(reader.read_labels(ref).nipple_interpolated).tolist() == [9]

    # The NPY header still advertises the full take, but the future bytes are gone.
    path = folder / "frames.npy"
    with path.open("r+b") as stream:
        version = np.lib.format.read_magic(stream)
        assert version == (1, 0)
        np.lib.format.read_array_header_1_0(stream)
        stream.truncate(stream.tell() + frames[:5].nbytes)
    np.testing.assert_array_equal(
        reader.read_inference(ref, physical_actions=sample.physical_actions, action_dt_s=sample.action_dt_s).history,
        frames[:5],
    )
    with pytest.raises(ClinicalDataError, match="native image data"):
        reader.read_training(ref)


def test_action_scale_and_physical_static():
    with pytest.raises(ValueError, match="positive"):
        ActionStats(np.zeros(10), np.zeros(10))
    stats = ActionStats(STATIC, np.ones(10))
    np.testing.assert_array_equal(stats.normalize(STATIC), np.zeros(10))
    np.testing.assert_array_equal(physical_action_matrices(STATIC[None])[0], np.eye(4))


def test_roi_sidecar_is_bound_to_the_scored_take_and_start(tmp_path):
    folder, frames = _derived_take(tmp_path)
    reader = ClinicalUSData(tmp_path, [TakeSelection("u1")])
    ref = WindowRef("u1", 1)
    masks = np.zeros_like(frames[:21], dtype=bool)
    masks[10, 0, 0] = True
    values = dict(take_id="u1", start=1, nodule=masks, nipple=masks, nipple_interpolated=masks.any((1, 2)))
    np.savez_compressed(folder / "roi_1.npz", **values)
    np.testing.assert_array_equal(reader.read_labels(ref).nodule, masks)
    for change in (dict(take_id="u2"), dict(start=0), dict(nodule=masks[1:]), dict(nipple=np.zeros_like(masks))):
        np.savez_compressed(folder / "roi_1.npz", **(values | change))
        with pytest.raises(ClinicalDataError):
            reader.read_labels(ref)
        np.testing.assert_array_equal(reader.read_training(ref).history, frames[1:6])
