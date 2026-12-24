# SPDX-License-Identifier: OpenMDW-1.1

"""Offline US-0 reconstruction and causal-prefix evaluation on explicitly selected dev windows.

Run with python -m examples.umift.clinical_us.us0 --help. The selection JSON has
split="dev", takes=[{"take_id": ..., "normal_index_row": ...}], and ordered
windows=[{"take_id": ..., "start": ..., "strata": [...]}]. Start is the first
history frame, using a zero-based native frame index. The selection and all
images stay local. Standard output is a JSON report without source row or take IDs.
Derived data selections can omit normal_index_row. Optional stratification tags
are weak_nodule, small_nodule, multi_nodule and batch_1 through batch_6.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, uniform_filter

HISTORY = 5
WINDOW = 21
COMPARISONS = ("original", "preprocessing", "wan_vae", "copy_current")
STRATA = {"weak_nodule", "small_nodule", "multi_nodule", *(f"batch_{i}" for i in range(1, 7))}


def _resize(video: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if video.shape[-2:] == size:
        return video
    return np.stack([np.asarray(Image.fromarray(frame).resize(size[::-1], Image.Resampling.BILINEAR)) for frame in video])


@dataclass(frozen=True)
class Geometry:
    original: tuple[int, int]
    content: tuple[int, int]
    # Top, bottom, left, right.
    padding: tuple[int, int, int, int]

    @classmethod
    def make(cls, shape: tuple[int, int], multiple: int, resize_long_edge: int | None) -> Geometry:
        content = shape if resize_long_edge is None else tuple(max(1, round(i * resize_long_edge / max(shape))) for i in shape)
        dh, dw = (-content[0]) % multiple, (-content[1]) % multiple
        return cls(shape, content, (dh // 2, dh - dh // 2, dw // 2, dw - dw // 2))

    def pad_uint8(self, frames: np.ndarray) -> np.ndarray:
        top, bottom, left, right = self.padding
        return np.pad(_resize(frames, self.content), ((0, 0), (top, bottom), (left, right)))

    def encode(self, frames: np.ndarray) -> np.ndarray:
        normalized = self.pad_uint8(frames).astype(np.float32) * (2.0 / 255.0) - 1.0
        return np.repeat(normalized[None, None], 3, axis=1)

    def crop(self, rgb: np.ndarray) -> np.ndarray:
        top, _, left, _ = self.padding
        height, width = self.content
        return rgb[..., top : top + height, left : left + width]

    def restore(self, rgb: np.ndarray) -> np.ndarray:
        gray = (self.crop(rgb).mean(axis=1)[0] + 1.0) * 127.5
        return _resize(np.clip(gray, 0, 255), self.original)


def encode_decode(codec, frames: np.ndarray, device: str, atol: float) -> tuple[np.ndarray, dict]:
    """Call the native Wan codec with independent caches and retain no latent files."""
    import torch

    def encode(video, length):
        codec.clear_encoder_cache()
        latent = codec.encode(video)
        height, width = video.shape[-2:]
        if tuple(latent.shape) != (1, 48, length, height // 16, width // 16) or not torch.isfinite(latent).all():
            raise RuntimeError("Wan returned an invalid latent tensor.")
        return latent

    with torch.inference_mode():
        video = torch.from_numpy(frames).to(device)
        history = encode(video[:, :, :HISTORY].contiguous(), 2)
        full = encode(video, 6)
        # Invert each future pixel within [-1,1]. Keep the same history and batch shape.
        changed = video.clone()
        changed[:, :, HISTORY:].neg_()
        if not torch.any(changed[:, :, HISTORY:] != video[:, :, HISTORY:]):
            raise ValueError("The replacement future must differ from the original future.")
        replaced = encode(changed, 6)
        prefixes = (history.float(), full[:, :, :2].float(), replaced[:, :, :2].float())
        errors = {
            "history_vs_full": (prefixes[0] - prefixes[1]).abs().max().item(),
            "history_vs_replaced": (prefixes[0] - prefixes[2]).abs().max().item(),
            "full_vs_replaced": (prefixes[1] - prefixes[2]).abs().max().item(),
        }
        # Wan's decode clears its decoder state on entry and exit with this flag.
        reconstruction = codec.decode(full, clear_decoder_cache=True)
        if reconstruction.shape != video.shape or not torch.isfinite(reconstruction).all():
            raise RuntimeError("Wan returned an invalid reconstruction tensor.")
        return reconstruction.float().cpu().numpy(), {
            "max_abs": errors,
            "atol": atol,
            "passed": all(value <= atol for value in errors.values()),
            "full_latent_shape": list(full.shape),
        }


def _local_statistics(reference, prediction):
    # Population moments with a 7x7 uniform window; reflected borders retain edge ROIs.
    window = 7
    mean_ref, mean_pred = uniform_filter(reference, window), uniform_filter(prediction, window)
    var_ref = np.maximum(0, uniform_filter(reference**2, window) - mean_ref**2)
    var_pred = np.maximum(0, uniform_filter(prediction**2, window) - mean_pred**2)
    cov = uniform_filter(reference * prediction, window) - mean_ref * mean_pred
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mean_ref * mean_pred + c1) * (2 * cov + c2)) / (
        (mean_ref**2 + mean_pred**2 + c1) * (var_ref + var_pred + c2)
    )
    return ssim, np.abs(np.sqrt(var_ref) - np.sqrt(var_pred)), np.sqrt(var_ref), np.sqrt(var_pred)


def _regions(nodule, nipple, interpolated, ring_px):
    background = ~(nodule | nipple)
    # The default cross structure yields a Manhattan-distance ring.
    return {
        "whole_image": np.ones_like(nodule),
        "unlabeled_background": background,
        "nodule_inside": nodule,
        "nodule_surround": binary_dilation(nodule, iterations=ring_px) & background,
        "nipple_box_with_background": nipple,
        "nipple_key_box": nipple & (interpolated is not None and not interpolated),
        "nipple_interpolated_box": nipple & (interpolated is not None and interpolated),
        "nipple_box_interpolation_unknown": nipple & (interpolated is None),
        "nipple_surround": binary_dilation(nipple, iterations=ring_px) & background,
        "overlap": nodule & nipple,
    }


def _compare(reference, prediction, nodule, nipple, interpolated, ring_px, first_frame):
    """Mean per-frame statistics and support within one window and comparison."""
    acc = defaultdict(list)
    interpolation = [None] * WINDOW if interpolated is None else interpolated
    previous = None
    for frame in range(first_frame, WINDOW):
        if frame:
            prev_ref, prev_pred = reference[frame - 1], prediction[frame - 1]
        ref, pred = reference[frame], prediction[frame]
        mae = np.abs(pred - ref)
        ssim, contrast, std_ref, std_pred = _local_statistics(ref, pred)
        gx_ref, gy_ref = np.diff(ref, axis=1), np.diff(ref, axis=0)
        gx_pred, gy_pred = np.diff(pred, axis=1), np.diff(pred, axis=0)
        grad_x = np.abs(np.abs(gx_pred) - np.abs(gx_ref))
        grad_y = np.abs(np.abs(gy_pred) - np.abs(gy_ref))
        regions = _regions(nodule[frame], nipple[frame], interpolation[frame], ring_px)
        if frame and previous is None:
            previous = _regions(nodule[frame - 1], nipple[frame - 1], interpolation[frame - 1], ring_px)
        phase = "history" if frame < HISTORY else "future"
        for name, region in regions.items():
            phases = ("all_frames", phase)
            count = int(region.sum())
            if count:
                x = region[:, 1:] & region[:, :-1]
                y = region[1:] & region[:-1]
                edges = x.sum() + y.sum()
                # 16 equal bins of native 8-bit grayscale, normalized within this frame and ROI.
                h_ref = np.bincount((np.rint(ref[region]) // 16).astype(np.intp), minlength=16) / count
                h_pred = np.bincount((np.rint(pred[region]) // 16).astype(np.intp), minlength=16) / count
                values = {
                    "gray_mae_8bit": mae[region].mean(),
                    "ssim": ssim[region].mean(),
                    "histogram_tv_16bins": 0.5 * np.abs(h_pred - h_ref).sum(),
                    "reference_local_rms_8bit": std_ref[region].mean(),
                    "candidate_local_rms_8bit": std_pred[region].mean(),
                    "local_rms_mae_8bit": contrast[region].mean(),
                }
                if edges:
                    values["gradient_magnitude_mae_8bit"] = (grad_x[x].sum() + grad_y[y].sum()) / edges
                for category in phases:
                    for metric, value in values.items():
                        acc[category, name, metric].append(float(value))
            if frame:
                tracked = region & previous[name]
                if tracked.any():
                    delta_ref = (ref - prev_ref)[tracked]
                    delta_pred = (pred - prev_pred)[tracked]
                    values = {
                        "reference_abs_frame_delta_8bit": np.abs(delta_ref).mean(),
                        "candidate_abs_frame_delta_8bit": np.abs(delta_pred).mean(),
                        "frame_delta_residual_8bit": np.abs(delta_pred - delta_ref).mean(),
                    }
                    temporal_phases = phases
                    if frame >= HISTORY and (frame - HISTORY) % 4 == 0:
                        temporal_phases += ("future_group_boundary",)
                    for category in temporal_phases:
                        for metric, value in values.items():
                            acc[category, name, metric].append(float(value))
        previous = regions
    return {key: (float(np.mean(values)), len(values)) for key, values in acc.items()}


def evaluate_window(codec, frames, labels, args):
    nodule, nipple, interpolated = labels
    if (
        frames.ndim != 3 or frames.shape[0] != WINDOW or frames.dtype != np.uint8
        or any(mask.shape != frames.shape or mask.dtype != np.bool_ for mask in (nodule, nipple))
        or (interpolated is not None and (interpolated.shape != (WINDOW,) or interpolated.dtype != np.bool_))
    ):
        raise ValueError("US-0 expects 21 uint8 grayscale frames and aligned boolean labels.")
    geometry = Geometry.make(frames.shape[-2:], args.pad_multiple, args.resize_long_edge)
    video = geometry.encode(frames)
    pre = geometry.restore(video)
    error = np.abs(pre - frames)
    error_nearest = np.abs(np.rint(pre) - frames)
    raw_reconstruction, prefix = encode_decode(codec, video, args.device, args.prefix_atol)
    content = geometry.crop(raw_reconstruction)[0]
    rgb_spread = (content.max(axis=0) - content.min(axis=0)) * 127.5
    reconstruction = geometry.restore(raw_reconstruction)
    copied = np.broadcast_to(frames[HISTORY - 1], frames.shape).astype(np.float32)
    reference = frames.astype(np.float32)
    pictures = dict(zip(COMPARISONS, (frames, pre, reconstruction, copied), strict=True))
    metrics = {
        variant: _compare(reference, pictures[variant], *labels, args.ring_px, first_frame)
        for variant, first_frame in (("preprocessing", 0), ("wan_vae", 0), ("copy_current", HISTORY))
    }
    # The copy baseline only has future measurements.
    metrics["copy_current"] = {
        key: value for key, value in metrics["copy_current"].items() if key[0] != "all_frames"
    }
    return pictures, metrics, prefix, {
        "original_hw": list(geometry.original),
        "content_hw": list(geometry.content),
        "padding_tblr": list(geometry.padding),
        "roundtrip_max_abs_8bit": float(error.max()),
        "roundtrip_max_abs_rounded_8bit": int(error_nearest.max()),
        "native_geometry_exact_after_rounding": (
            not bool(error_nearest.max()) if geometry.content == geometry.original else None
        ),
        "full_latent_shape": prefix["full_latent_shape"],
        "mean_rgb_channel_spread_8bit": float(rgb_spread.mean()),
        "max_rgb_channel_spread_8bit": float(rgb_spread.max()),
        "rgb_out_of_range_fraction": float(np.mean((content < -1) | (content > 1))),
    }


def _window_strata(nodule, nipple, interpolated):
    nodule_present = nodule.any(axis=(1, 2))
    nipple_present = nipple.any(axis=(1, 2))
    both = nodule_present & nipple_present
    edges = np.diff(np.r_[False, nodule_present, False].astype(np.int8))
    # Require both event boundaries to be observed inside the window.
    short = any(0 < s and e < WINDOW and 2 <= e - s <= 4
                for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True))
    nipple_edge = nipple[:, (0, -1), :].any() or nipple[:, :, (0, -1)].any()
    return [name for name, condition in (
        ("negative_window", not (nodule_present | nipple_present).any()),
        ("has_nodule", nodule_present.any()),
        ("nodule_event_2_to_4_frames", short),
        ("nipple_at_image_edge", nipple_edge),
        ("has_key_nipple_box", interpolated is not None and (nipple_present & ~interpolated).any()),
        ("has_interpolated_nipple_box", interpolated is not None and (nipple_present & interpolated).any()),
        ("has_nipple_box_interpolation_unknown", interpolated is None and nipple_present.any()),
        ("nodule_and_nipple_same_frame", both.any()),
    ) if condition]


def _review_rows(pictures, masks, index, margin, max_width):
    """Prepare aligned full frames and crops in memory for interactive local review."""
    height, width = pictures["original"].shape[-2:]
    boxes = [("Full frame", (0, 0, width, height))]
    for name, mask in zip(("Nodule", "Nipple box"), masks, strict=True):
        # Use the window-wide target extent to permit before/during/after inspection.
        ys, xs = np.nonzero(mask.any(axis=0))
        if len(ys):
            boxes.append((name, (
                max(0, xs.min() - margin), max(0, ys.min() - margin),
                min(width, xs.max() + 1 + margin), min(height, ys.max() + 1 + margin),
            )))
    rows = []
    for name, box in boxes:
        row = []
        for variant in COMPARISONS:
            pixels = pictures[variant][index] if variant != "copy_current" or index >= HISTORY else None
            original = np.zeros((height, width), dtype=np.uint8) if pixels is None else np.rint(pixels).astype(np.uint8)
            photo = Image.fromarray(original).crop(box)
            if photo.width > max_width:
                photo = photo.resize((max_width, max(1, round(photo.height * max_width / photo.width))), Image.Resampling.BILINEAR)
            row.append(photo)
        rows.append((name, row))
    return rows


def review(pictures, nodule, nipple, margin):
    import tkinter as tk

    from PIL import ImageTk

    root = tk.Tk()
    root.title("US-0 local review")
    # A scrollable grid keeps both the full frames and native-coordinate crops inspectable.
    canvas = tk.Canvas(root)
    scroll = tk.Scrollbar(root, orient="vertical", command=canvas.yview)
    scroll.pack(side="right", fill="y")
    canvas.pack(side="bottom", fill="both", expand=True)
    canvas.configure(yscrollcommand=scroll.set)
    grid = tk.Frame(canvas)
    canvas.create_window((0, 0), window=grid, anchor="nw")
    max_width = max(1, (root.winfo_screenwidth() - 80) // 4)
    canvas.configure(width=max_width * 4, height=int(root.winfo_screenheight() * 0.7))
    grid.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))

    def show(value):
        index = int(value)
        for child in grid.winfo_children():
            child.destroy()
        for col, title in enumerate(("Original", "Preprocessing", "Wan VAE", "Copy current (future only)")):
            tk.Label(grid, text=title).grid(row=0, column=col)
        for row, (name, photos) in enumerate(_review_rows(pictures, (nodule, nipple), index, margin, max_width)):
            tk.Label(grid, text=name).grid(row=2 * row + 1, columnspan=4)
            for col, photo in enumerate(photos):
                if col == 3 and index < HISTORY:
                    tk.Label(grid, text="Unavailable during history").grid(row=2 * row + 2, column=col)
                else:
                    loaded = ImageTk.PhotoImage(photo)
                    label = tk.Label(grid, image=loaded)
                    label.image = loaded
                    label.grid(row=2 * row + 2, column=col)

    slider = tk.Scale(root, from_=0, to=WINDOW - 1, orient="horizontal",
                      label="Frame within window (current frame = 4)", command=show)
    slider.pack(side="top", fill="x")
    slider.set(HISTORY - 1)
    show(HISTORY - 1)
    root.mainloop()


def _nas_png_path(path: Path) -> Path:
    resolved = path.resolve()
    nas = (Path.home() / "nas").resolve()
    if not nas.is_mount() or not resolved.is_relative_to(nas):
        raise ValueError("Review output must be under the mounted ~/nas.")
    if resolved.suffix.lower() != ".png" or not resolved.parent.is_dir() or resolved.exists():
        raise ValueError("Review output must be a new PNG in an existing NAS directory.")
    return resolved


def write_review_png(path, pictures, masks, frame_indexes, margin):
    """Save aligned anonymous grayscale panels in a new private PNG on the mounted NAS."""
    destination = _nas_png_path(path)
    panels = [
        (frame, _review_rows(pictures, masks, frame, margin, pictures["original"].shape[-1]))
        for frame in frame_indexes
    ]
    tile_width = pictures["original"].shape[-1]
    title_height = 22
    width = 4 * tile_width
    height = title_height + sum(
        title_height + sum(title_height + photos[0].height for _, photos in rows) for _, rows in panels
    )
    canvas = Image.new("L", (width, height))
    draw = ImageDraw.Draw(canvas)
    for col, name in enumerate(("Original", "Preprocessing", "Wan VAE", "Copy current (future only)")):
        draw.text((col * tile_width + 4, 4), name, fill=255)
    y = title_height
    for frame, rows in panels:
        draw.text((4, y + 4), f"Frame {frame} (current frame = 4)", fill=255)
        y += title_height
        for name, photos in rows:
            draw.text((4, y + 4), name, fill=255)
            y += title_height
            for col, photo in enumerate(photos):
                canvas.paste(photo, (col * tile_width, y))
            y += photos[0].height
    # O_EXCL prevents overwriting another output, including a newly installed symlink.
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            canvas.save(handle, format="PNG")
    except OSError:
        destination.unlink(missing_ok=True)
        raise


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local clinical data root.")
    parser.add_argument("--selection", type=Path, required=True, help="Local JSON of explicitly approved dev windows.")
    parser.add_argument("--vae", type=Path, required=True, help="Local Wan2.2 VAE checkpoint.")
    parser.add_argument("--device", required=True, help="PyTorch device, such as cpu or cuda:0.")
    parser.add_argument("--dtype", required=True, choices=("float32", "bfloat16", "float16"))
    parser.add_argument("--encode-chunk-frames", type=int, required=True)
    parser.add_argument("--prefix-atol", type=float, required=True)
    parser.add_argument("--prefix-tolerance-source", required=True, help="Public provenance of the chosen absolute tolerance.")
    parser.add_argument("--pad-multiple", type=int, required=True, help="Use 32 for the documented 608x672 native candidate.")
    parser.add_argument("--resize-long-edge", type=int, help="Optional isotropic resize before padding. Omit for native size.")
    parser.add_argument("--ring-px", type=int, required=True, help="ROI outside-ring width in native pixels.")
    parser.add_argument("--max-dt-s", type=float, help="Optional maximum native frame interval from the locked protocol.")
    parser.add_argument("--review-window", type=int, help="Zero-based window index for local review or PNG export.")
    parser.add_argument("--review-margin-px", type=int, help="Required native-pixel crop margin when enabling review.")
    parser.add_argument("--show-review", action="store_true", help="Open the chosen window locally in Tk.")
    parser.add_argument("--review-output", type=Path, help="New PNG below the mounted ~/nas for de-identified images.")
    parser.add_argument("--review-frame", type=int, action="append", help="Frame within the window to export; repeat as needed.")
    parser.add_argument("--review-is-deidentified", action="store_true",
                        help="Confirm the selected frames were reviewed for and contain no burned-in identifiers.")
    return parser


def _read_selection(path):
    from examples.umift.clinical_us.data import TakeSelection, WindowRef

    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        if body["split"] != "dev":
            raise ValueError("US-0 expects a dev selection.")
        takes = [TakeSelection(r["take_id"], r.get("normal_index_row")) for r in body["takes"]]
        windows = [(WindowRef(r["take_id"], r["start"]), set(r.get("strata", []))) for r in body["windows"]]
        if not windows or len({ref for ref, _ in windows}) != len(windows) or any(
            strata - STRATA for _, strata in windows
        ):
            raise ValueError("Select unique windows and use only documented stratum labels.")
    except (OSError, KeyError, TypeError, ValueError):
        raise ValueError("Invalid US-0 dev selection.") from None
    return takes, windows


def _load_wan(path, device, dtype, chunk):
    import torch

    from cosmos_framework.runtime.manifests.wan2pt2 import WanVAE

    return WanVAE(vae_pth=str(path), device=torch.device(device), dtype=getattr(torch, dtype),
                  temporal_window=chunk, encode_exact_durations=[HISTORY, WINDOW])


def main() -> int:
    parser = _parser()
    args = parser.parse_args()
    if args.pad_multiple < 16 or args.pad_multiple % 16 or args.encode_chunk_frames < 4 or args.encode_chunk_frames % 4:
        parser.error("The spatial pad multiple and temporal chunk size must be positive multiples of 16 and 4 respectively.")
    if args.ring_px <= 0 or (args.resize_long_edge is not None and args.resize_long_edge <= 0):
        parser.error("Ring width and any supplied resize length must be positive.")
    if args.max_dt_s is not None and (not np.isfinite(args.max_dt_s) or args.max_dt_s <= 0):
        parser.error("Any maximum time interval must be finite and positive.")
    if not np.isfinite(args.prefix_atol) or args.prefix_atol < 0 or not args.prefix_tolerance_source.strip():
        parser.error("A finite nonnegative prefix tolerance and its provenance are required.")
    if args.show_review or args.review_output is not None:
        if args.review_window is None or args.review_margin_px is None or args.review_margin_px < 0:
            parser.error("Review requires a window and a nonnegative native-pixel crop margin.")
    if args.review_output is not None:
        if not args.review_is_deidentified or not args.review_frame or any(not 0 <= f < WINDOW for f in args.review_frame):
            parser.error("PNG export requires de-identification confirmation and at least one valid --review-frame.")
        _nas_png_path(args.review_output)

    from examples.umift.clinical_us.data import ClinicalUSData

    takes, windows = _read_selection(args.selection)
    if args.review_window is not None and not 0 <= args.review_window < len(windows):
        parser.error("Review window is outside the selected window list.")
    try:
        source = ClinicalUSData(args.root, takes, max_dt_s=args.max_dt_s)
    except (OSError, ValueError, KeyError):
        raise RuntimeError("Could not open the approved normal index.") from None
    checkpoint = args.vae.resolve(strict=True)
    if not checkpoint.is_file():
        parser.error("The VAE checkpoint must be a regular local file.")
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    # The repository's Wan loader logs to stdout by default. Keep stdout valid JSON.
    with redirect_stdout(sys.stderr):
        codec = _load_wan(checkpoint, args.device, args.dtype, args.encode_chunk_frames)

    measurements = defaultdict(lambda: defaultdict(list))
    coverage = defaultdict(int)
    prefix_errors = defaultdict(float)
    failures = 0
    details = []
    for index, (ref, supplied_strata) in enumerate(windows):
        try:
            window = source.read_training(ref)
            labels = source.read_labels(ref)
        except (OSError, KeyError, ValueError, RuntimeError):
            raise RuntimeError(f"Could not read selected window at zero-based position {index}.") from None
        frames = np.concatenate((window.history, window.future))
        masks = labels.nodule, labels.nipple, labels.nipple_interpolated
        pictures, metrics, prefix, window_info = evaluate_window(codec, frames, masks, args)
        failures += int(not prefix["passed"] or window_info["native_geometry_exact_after_rounding"] is False)
        dt = np.concatenate((np.diff(window.history_elapsed_s), window.action_dt_s))
        details.append({
            **window_info, "prefix_max_abs": prefix["max_abs"],
            "min_frame_interval_s": float(dt.min()), "max_frame_interval_s": float(dt.max()),
            "future_duration_s": float(np.sum(window.action_dt_s)),
        })
        for pair, error in prefix["max_abs"].items():
            prefix_errors[pair] = max(prefix_errors[pair], error)
        # Each ROI metric gives equal weight to supported frames within windows, then to supported windows.
        for group in ("all_windows", *_window_strata(*masks), *sorted(supplied_strata)):
            coverage[group] += 1
            for variant, values in metrics.items():
                for key, value in values.items():
                    measurements[group][variant, *key].append(value)
        if index == args.review_window:
            if args.show_review:
                review(pictures, labels.nodule, labels.nipple, args.review_margin_px)
            if args.review_output is not None:
                write_review_png(args.review_output, pictures, masks[:2], args.review_frame, args.review_margin_px)

    import torch

    groups = {}
    for group, values in measurements.items():
        report = {}
        for (variant, phase, region, metric), observations in values.items():
            target = report.setdefault(variant, {}).setdefault(phase, {}).setdefault(region, {})
            target[metric] = {
                "mean": float(np.mean([value for value, _ in observations])),
                "windows": len(observations),
                "frames_or_pairs": sum(count for _, count in observations),
            }
        groups[group] = report
    print(json.dumps({
        "split": "dev",
        "windows": len(windows),
        "coverage": coverage,
        "comparisons": groups,
        "checkpoint_sha256": digest.hexdigest(),
        "geometry_and_rgb": details,
        "runtime": {
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "device": args.device, "dtype": args.dtype,
            "encode_chunk_frames": args.encode_chunk_frames, "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "cudnn_version": torch.backends.cudnn.version() if args.device.startswith("cuda") else None,
        },
        "prefix": {
            "max_abs": prefix_errors, "atol": args.prefix_atol, "tolerance_source": args.prefix_tolerance_source,
            "passed": all(error <= args.prefix_atol for error in prefix_errors.values()),
        },
        "roi_ring_px": args.ring_px,
        "max_dt_s": args.max_dt_s,
        "failures": failures,
    }, allow_nan=False, indent=2))
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
