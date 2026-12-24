# SPDX-License-Identifier: OpenMDW-1.1

"""Export lossless US-1 inputs without names, absolute times, header or row IDs.

Use only with the locally approved normal index and a raw-image-only acquisition.
Keep the private mapping local. The blind set is not part of this export.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .data import ClinicalUSData, TakeSelection


def write_take(root, row, take_id, stream):
    import read_us_codex as native

    if not re.fullmatch("[0-9a-f]{20}", take_id) or row["excluded"]:
        raise ValueError("Expected a normal take and an opaque export name")
    m = native.metadata(row, root)
    time = m["timestamp_s"] - m["timestamp_s"][0]
    if not np.all(np.diff(time) > 0) or not np.all(m["image_status"] == "OK"):
        raise ValueError("Unexpected timing or image status")
    meta = io.BytesIO()
    np.savez(meta, time_s=time, valid=m["pose_valid"], tracker_from_plane_mm=m["tracker_from_plane_mm"])
    digest = hashlib.sha256()
    n = row["frames"]
    with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as z:
        z.writestr("metadata.npz", meta.getvalue())
        with z.open("frames.npy", mode="w", force_zip64=True) as f:
            np.lib.format.write_array_header_1_0(f, dict(descr="|u1", fortran_order=False, shape=(n, 600, 650)))
            count = 0
            for i, img in native.frames(row, root=root):
                if i != count or img.shape != (600, 650) or img.dtype != np.uint8:
                    raise ValueError("Unexpected frame geometry or order")
                digest.update(img)
                f.write(img)
                count += 1
            if n != count:
                raise ValueError("Incomplete take")
    return dict(take_id=take_id, frames=n, pixel_sha256=digest.hexdigest())


def export(root, private, destination, split):
    mapping = json.loads((private / "mapping.json").read_bytes())
    summary = json.loads((private / "summary.json").read_bytes())
    data = (root / "index/sequences.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != mapping["index_sha256"]:
        raise ValueError("Source index changed")
    rows = [json.loads(line) for line in data.splitlines()]
    selection = mapping["splits"][split]
    native = ClinicalUSData(root, [TakeSelection(e["take_id"], e["normal_index_row"]) for e in selection])
    destination.mkdir(mode=0o700, parents=False)
    windows = [dict(take_id=r.take_id, start=r.start) for r in native.iter_windows()]
    if len(windows) != summary["splits"][split]["windows"]["eligible"]:
        raise ValueError("Eligible window count mismatch")
    manifest = dict(
        split=split, action_stats=summary["stats"], max_dt_s=None, windows=windows,
        selections=[dict(take_id=e["take_id"], normal_index_row=None) for e in selection],
    )
    if split == "dev":
        manifest["groups"] = {e["take_id"]: e["group"] for e in selection}
    (destination / "roster.json").write_text(json.dumps(manifest, separators=(",", ":")))

    def convert(entry):
        target = destination / (entry["take_id"] + ".zip")
        tmp = target.with_suffix(".part")
        with tmp.open("xb") as stream:
            result = write_take(root, rows[entry["normal_index_row"]], entry["take_id"], stream)
        tmp.rename(target)
        return result

    with ThreadPoolExecutor(max_workers=3) as pool, (destination / "pixels.jsonl").open("x") as log:
        for i, item in enumerate(pool.map(convert, selection)):
            print(json.dumps(item), file=log, flush=True)
            print(split, i + 1, "/", len(selection), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "dev"], required=True)
    args = parser.parse_args()
    os.umask(0o077)
    nas = (Path.home() / "nas").resolve()
    if not nas.is_mount() or not args.target.resolve().is_relative_to(nas / "research-tmp-codex"):
        parser.error("A mounted NAS research scratch directory is required.")
    export(args.root, args.private, args.target, args.split)
