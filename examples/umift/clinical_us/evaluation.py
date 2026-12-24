# SPDX-License-Identifier: OpenMDW-1.1

"""US-1A/B future-frame evaluation, patient-level paired summaries and local review."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from examples.umift.clinical_us.us0 import _local_statistics, _regions

VARIANTS = ("correct", "static", "mismatch", "copy")
CONTROLS = VARIANTS[1:]
FRAMES = 16
PANELS = (
    ("Copy current frame", "copy"),
    ("Unadapted Edge | research generated", "base_correct"),
    ("Correct motion | research generated", "correct"),
    ("Static motion | research generated", "static"),
    ("Mismatched motion | research generated", "mismatch"),
    ("Real subsequent frames", "target"),
)


@dataclass(frozen=True, repr=False)
class WindowScores:
    """Transient scores; patient_id is only used to keep resampling groups intact."""

    patient_id: str
    frames: list[dict]
    failures: dict[str, str]


def _image(value, shape):
    image = np.asarray(value)
    if image.shape != shape:
        raise ValueError("unexpected_image_shape")
    if image.dtype.kind not in "uif" or not np.isfinite(image).all():
        raise ValueError("invalid_image_values")
    if image.min() < 0 or image.max() > 255:
        raise ValueError("image_outside_8bit_range")
    return image.astype(np.float32, copy=False)


def _target(value, elapsed_s):
    target = np.asarray(value)
    if target.ndim != 3 or target.shape[0] != FRAMES or min(target.shape) <= 0:
        raise ValueError("Target must be 16 grayscale images in native coordinates.")
    target = _image(target, target.shape)
    elapsed = np.asarray(elapsed_s, dtype=np.float64)
    if elapsed.shape != (FRAMES,) or not np.isfinite(elapsed).all():
        raise ValueError("Provide all 16 finite target timestamps in seconds relative to the current frame.")
    dt = np.diff(elapsed, prepend=0)
    if np.any(dt <= 0):
        raise ValueError("Elapsed time must be strictly positive and increasing.")
    return target, elapsed, dt


def _mask(value, shape):
    if value is None:
        return np.zeros(shape, dtype=bool)
    mask = np.asarray(value)
    if mask.shape != shape or mask.dtype != np.bool_:
        raise ValueError("Each supplied ROI must be a boolean array aligned to the target.")
    return mask


def _frame_metrics(reference, prediction, regions, temporal):
    error = np.abs(prediction - reference)
    ssim, contrast, _, _ = _local_statistics(reference, prediction)
    gradient_x = np.abs(np.abs(np.diff(prediction, axis=1)) - np.abs(np.diff(reference, axis=1)))
    gradient_y = np.abs(np.abs(np.diff(prediction, axis=0)) - np.abs(np.diff(reference, axis=0)))
    result = {}
    for name, mask in regions.items():
        pixels = int(mask.sum())
        if not pixels:
            continue
        adjacent_x = mask[:, 1:] & mask[:, :-1]
        adjacent_y = mask[1:] & mask[:-1]
        edges = int(adjacent_x.sum() + adjacent_y.sum())
        metrics = {
            "pixels": pixels, "mae_8bit": float(error[mask].mean()), "ssim": float(ssim[mask].mean()),
            "local_rms_mae_8bit": float(contrast[mask].mean()),
            "gradient_magnitude_mae_8bit": (
                float((gradient_x[adjacent_x].sum() + gradient_y[adjacent_y].sum()) / edges) if edges else None
            ),
        }
        if temporal is not None:
            prev_ref, prev_pred, previous_masks, dt = temporal
            previous_mask = previous_masks.get(name)
            if previous_mask is not None:
                overlap = mask & previous_mask
                if overlap.any():
                    delta_ref = (reference - prev_ref)[overlap]
                    delta_pred = (prediction - prev_pred)[overlap]
                    metrics.update({
                        "temporal_pixels": int(overlap.sum()),
                        "reference_abs_rate_8bit_s": float(np.abs(delta_ref).mean() / dt),
                        "candidate_abs_rate_8bit_s": float(np.abs(delta_pred).mean() / dt),
                        "temporal_residual_8bit_s": float(np.abs(delta_pred - delta_ref).mean() / dt),
                    })
        result[name] = metrics
    return result


def score_window(
    *, patient_id, target, correct, static, mismatch, copy, elapsed_s,
    nodule=None, nipple=None, ring_px, current=None,
) -> WindowScores:
    """Compare matched 16-frame predictions in the original grayscale coordinates.

    A branch with missing or invalid predictions is counted as a failed window.
    Rate errors use actual seconds and the intersection of adjacent target ROIs.
    If current is supplied, the first temporal pair is scored for the full image.
    """
    if not isinstance(patient_id, str) or not patient_id:
        raise ValueError("A nonempty, caller-assigned patient group is required.")
    if type(ring_px) is not int or ring_px <= 0:
        raise ValueError("The local ring must be a positive native-pixel width.")
    target, elapsed, dt = _target(target, elapsed_s)
    if current is not None:
        current = _image(current, target.shape[1:])
    have_labels = nodule is not None and nipple is not None
    nodule = _mask(nodule, target.shape)
    nipple = _mask(nipple, target.shape)

    branches = {}
    failures = {}
    for name, prediction in zip(VARIANTS, (correct, static, mismatch, copy), strict=True):
        if prediction is None:
            failures[name] = "missing_prediction"
            continue
        try:
            branches[name] = _image(prediction, target.shape)
        except (ValueError, TypeError) as exc:
            reason = str(exc)
            failures[name] = reason if reason in {
                "unexpected_image_shape", "invalid_image_values", "image_outside_8bit_range",
            } else "invalid_prediction"

    frames = []
    previous_regions = {"whole_image": np.ones(target.shape[1:], dtype=bool)}
    for index, (time, interval) in enumerate(zip(elapsed, dt, strict=True)):
        regions = _regions(nodule[index], nipple[index], None, ring_px)
        regions.pop("nipple_key_box")
        regions.pop("nipple_interpolated_box")
        regions.pop("nipple_box_interpolation_unknown")
        if not have_labels:
            regions.pop("unlabeled_background")
        observations = {}
        for branch, prediction in branches.items():
            temporal = None
            if index or current is not None:
                previous_target = target[index - 1] if index else current
                previous_prediction = prediction[index - 1] if index else current
                temporal = previous_target, previous_prediction, previous_regions, interval
            observations[branch] = _frame_metrics(target[index], prediction[index], regions, temporal)
        frames.append({"frame": index + 1, "elapsed_s": float(time), "dt_s": float(interval), "branches": observations})
        previous_regions = regions
    return WindowScores(patient_id, frames, failures)


def _window_means(score: WindowScores):
    values = defaultdict(list)
    for frame in score.frames:
        for branch, regions in frame["branches"].items():
            for region, metrics in regions.items():
                for name, value in metrics.items():
                    if name not in ("pixels", "temporal_pixels") and value is not None:
                        values[branch, region, name].append(value)
    return {key: float(np.mean(series)) for key, series in values.items()}


def summarize_patients(scores: Iterable[WindowScores], *, bootstrap_draws, seed, confidence) -> dict:
    """Average frames within a window, then windows within each patient.

    Motion gains pair branch MAEs on matching windows before any averaging.
    CIs are percentile patient bootstraps; one patient cannot supply a CI.
    Returned patient-level gains are sorted anonymously.
    """
    if type(bootstrap_draws) is not int or bootstrap_draws < 1 or not 0 < confidence < 1:
        raise ValueError("Set a positive bootstrap draw count and confidence in (0, 1).")
    scores = list(scores)
    if not scores:
        raise ValueError("Report requires at least one evaluated window.")
    rng = np.random.default_rng(seed)
    metrics_by_patient = defaultdict(lambda: defaultdict(list))
    paired_by_patient = {control: defaultdict(list) for control in CONTROLS}
    reasons = {branch: Counter() for branch in VARIANTS}
    failures = 0
    people_with_failures = set()
    for sample in scores:
        means = _window_means(sample)
        if sample.failures:
            failures += 1
            people_with_failures.add(sample.patient_id)
        for branch, reason in sample.failures.items():
            reasons[branch][reason] += 1
        for key, value in means.items():
            metrics_by_patient[key][sample.patient_id].append(value)
        correct = means.get(("correct", "whole_image", "mae_8bit"))
        for control in CONTROLS:
            baseline = means.get((control, "whole_image", "mae_8bit"))
            if baseline is not None and correct is not None:
                paired_by_patient[control][sample.patient_id].append(baseline - correct)

    metrics = {}
    for (branch, region, name), patient_values in metrics_by_patient.items():
        patient_means = [np.mean(values) for values in patient_values.values()]
        metrics.setdefault(branch, {}).setdefault(region, {})[name] = {
            "mean": float(np.mean(patient_means)),
            "patients": len(patient_means),
            "windows": sum(map(len, patient_values.values())),
        }
    paired = {}
    for control, patient_values in paired_by_patient.items():
        effects = np.array(sorted(float(np.mean(values)) for values in patient_values.values()))
        n = len(effects)
        interval = None
        if n >= 2:
            samples = rng.choice(effects, size=(bootstrap_draws, n), replace=True).mean(axis=1)
            alpha = (1 - confidence) / 2
            interval = np.quantile(samples, [alpha, 1 - alpha]).tolist()
        paired[control] = {
            "gain_8bit": float(effects.mean()) if n else None,
            "ci_8bit": interval,
            "ci_crosses_zero": interval[0] <= 0 <= interval[1] if interval is not None else None,
            "patients": n,
            "paired_windows": sum(map(len, patient_values.values())),
            "anonymous_patient_gains_8bit": effects.tolist(),
        }
    n_people = len({score.patient_id for score in scores})
    return {
        "patients": n_people, "windows": len(scores), "failed_windows": failures,
        "failed_patients": len(people_with_failures), "failed_window_fraction": failures / len(scores),
        "failure_reasons_by_branch": {branch: dict(counts) for branch, counts in reasons.items()},
        "metrics": metrics, "paired_correct_vs": paired,
        "bootstrap": {"draws": bootstrap_draws, "seed": seed, "confidence": confidence},
    }


def select_candidate(
    candidates: Mapping[str, dict], *, max_correct_mae=None, min_gain, min_ci_lower=None, max_failed_windows,
) -> dict:
    """Filter on required endpoints; choose lowest eligible correct-motion MAE.

    Copy and visual/long-rollout assessments remain reportable endpoints.
    A confidence interval crossing zero is a flag unless a CI floor is supplied.
    """
    if (
        type(max_failed_windows) is not int or max_failed_windows < 0
        or not np.isfinite(min_gain)
        or (max_correct_mae is not None and not np.isfinite(max_correct_mae))
        or (min_ci_lower is not None and not np.isfinite(min_ci_lower))
    ):
        raise ValueError("Candidate limits must be finite and allowed failures must be a nonnegative integer.")
    results = {}
    eligible = {}
    for name, summary in candidates.items():
        failure_reasons = []
        flags = []
        mae = summary["metrics"].get("correct", {}).get("whole_image", {}).get("mae_8bit", {}).get("mean")
        if mae is None or (max_correct_mae is not None and mae > max_correct_mae):
            failure_reasons.append("correct_mae")
        if summary["failed_windows"] > max_failed_windows:
            failure_reasons.append("failed_windows")
        for control in ("static", "mismatch"):
            comparison = summary["paired_correct_vs"][control]
            gain = comparison["gain_8bit"]
            interval = comparison["ci_8bit"]
            if gain is None or gain <= min_gain:
                failure_reasons.append(f"{control}_gain")
            if interval is None:
                flags.append(f"{control}_ci_unavailable")
            elif comparison["ci_crosses_zero"]:
                flags.append(f"{control}_ci_includes_zero")
            if min_ci_lower is not None and (interval is None or interval[0] < min_ci_lower):
                failure_reasons.append(f"{control}_ci_floor")
        if not failure_reasons:
            eligible[name] = mae
        results[name] = {"eligible": not failure_reasons, "reasons": failure_reasons, "flags": flags}
    best = min(eligible.values()) if eligible else None
    return {"best_candidates": sorted(name for name, mae in eligible.items() if mae == best), "candidates": results}


def _review_frame(branches, time, index, font, *, rollout_index=None):
    height, width = branches["target"].shape[1:]
    banner, caption = 34, 28
    cell_width = max(width, 315)
    # H.264's broadly supported yuv420p needs even dimensions.
    out_width = (cell_width * 3 + 1) // 2 * 2
    out_height = (banner + 2 * (height + caption) + 1) // 2 * 2
    canvas = Image.new("RGB", (out_width, out_height), (8, 10, 13))
    draw = ImageDraw.Draw(canvas)
    position = f"Future {index + 1:02d}/{FRAMES}" if rollout_index is None else f"Rollout +{rollout_index}"
    draw.text(
        (8, 7), f"US-1 research review   |   {position}   |   t = +{time:.6f} s from current",
        font=font, fill=(235, 240, 246),
    )
    for i, (title, branch) in enumerate(PANELS):
        x, y = i % 3 * cell_width, banner + i // 3 * (height + caption)
        draw.text((x + 8, y + 4), title, font=font, fill=(235, 240, 246))
        prediction = branches.get(branch)
        if prediction is None:
            draw.text((x + 8, y + caption), "Unavailable", font=font, fill=(245, 180, 110))
        else:
            image = Image.fromarray(np.rint(prediction[index]).astype(np.uint8))
            canvas.paste(image, (x + (cell_width - width) // 2, y + caption))
    return canvas


def _review_path(path, output_root):
    root = Path(output_root).resolve(strict=True)
    destination = Path(path).resolve()
    if (
        not root.is_dir() or not destination.is_relative_to(root) or not destination.parent.is_dir()
        or destination.suffix.lower() != ".mp4" or destination.exists()
    ):
        raise ValueError("Choose a new MP4 inside an existing authorized private output directory.")
    # Do not write through the NAS mount point when the shared volume is offline.
    nas = (Path.home() / "nas").resolve()
    if destination.is_relative_to(nas) and not nas.is_mount():
        raise ValueError("The NAS output is not mounted.")
    return destination


@contextmanager
def long_review(path, *, output_root):
    """Encode one rollout block by block. Keep the current frame at zero and all true timestamps."""
    import av

    destination = _review_path(path, output_root)
    font = ImageFont.load_default(size=16)
    clock = Fraction(1, 1_000_000)
    previous, count = -1, 0
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        staging = Path(folder) / "rollout.mp4"
        with av.open(str(staging), "w", options={"movflags": "+faststart"}) as output:
            stream = output.add_stream("libx264", rate=20)
            stream.time_base = stream.codec_context.time_base = clock
            stream.pix_fmt = "yuv420p"

            def append(block):
                nonlocal previous, count
                for index, elapsed in enumerate(block.elapsed_s):
                    pts = round(float(elapsed) * 1_000_000)
                    if pts <= previous or (count == 0 and pts != 0):
                        raise ValueError("Long review timestamps must start at zero and increase across blocks.")
                    image = _review_frame(block.panels, elapsed, index, font, rollout_index=count)
                    if count == 0:
                        stream.width, stream.height = image.size
                    frame = av.VideoFrame.from_image(image)
                    frame.pts, frame.time_base = pts, clock
                    for packet in stream.encode(frame):
                        output.mux(packet)
                    previous = pts
                    count += 1

            yield append
            if not count:
                raise ValueError("No long review frames were received.")
            for packet in stream.encode():
                output.mux(packet)
        with destination.open("xb") as out:
            try:
                with staging.open("rb") as src:
                    shutil.copyfileobj(src, out)
            except OSError:
                destination.unlink(missing_ok=True)
                raise


def render_six_panel(
    path, *, copy, base_correct, correct, static, mismatch, target, elapsed_s, output_root,
) -> dict:
    """Write an anonymous VFR MP4 under the caller-authorized private output root.

    Frames use a microsecond track time base. Playback starts at the first future
    frame, with original elapsed times burned in relative to the current frame.
    A missing prediction is rendered as unavailable. Requires FFmpeg with libx264.
    """
    destination = _review_path(path, output_root)
    target, elapsed, _ = _target(target, elapsed_s)
    branches = {"target": target}
    for name, image in zip(
        ("copy", "base_correct", "correct", "static", "mismatch"),
        (copy, base_correct, correct, static, mismatch), strict=True,
    ):
        if image is not None:
            branches[name] = _image(image, target.shape)
    times_us = np.rint((elapsed - elapsed[0]) * 1_000_000).astype(np.int64)
    if np.any(np.diff(times_us) <= 0):
        raise ValueError("MP4 cannot represent distinct timestamps at microsecond resolution.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    font = ImageFont.load_default(size=16)
    frame = _review_frame(branches, elapsed[0], 0, font)
    # This pushdown maps each input frame number to an exact microsecond PTS.
    pts = str(times_us[-1])
    for i in range(FRAMES - 2, -1, -1):
        pts = f"if(eq(N,{i}),{times_us[i]},{pts})"
    with tempfile.TemporaryFile(dir=destination.parent) as error_log, tempfile.NamedTemporaryFile(
        dir=destination.parent, suffix=".mp4",
    ) as staging:
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{frame.width}x{frame.height}", "-r", "20", "-i", "-", "-an",
            "-vf", f"settb=1/1000000,setpts='{pts}'", "-fps_mode", "vfr",
            "-enc_time_base", "1:1000000", "-video_track_timescale", "1000000",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", staging.name,
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=error_log) as process:
            try:
                process.stdin.write(frame.tobytes())
                for i in range(1, FRAMES):
                    process.stdin.write(_review_frame(branches, elapsed[i], i, font).tobytes())
                process.stdin.close()
            except BrokenPipeError:
                pass
            if process.wait() != 0:
                error_log.seek(0)
                raise RuntimeError(f"FFmpeg could not render the review MP4. {error_log.read().decode(errors='replace')}")
        fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as output:
                shutil.copyfileobj(staging, output)
        except OSError:
            destination.unlink(missing_ok=True)
            raise
    return {"frames": FRAMES, "elapsed_s": elapsed.tolist(), "relative_pts_us": times_us.tolist()}
