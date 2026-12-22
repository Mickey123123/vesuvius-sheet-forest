"""Check the real offline example against the original mask and CT section.

    python -m examples.check_demo work/demo --out work/section.png

The checks use only NumPy, Pillow and the exported grids, independently of
the tracer, its coordinate transforms, the flattening code and the compiler.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def grid(folder):
    meta = json.loads((folder / "meta.json").read_text())
    layers = []
    for axis in "xyz":
        with Image.open(folder / f"{axis}.tif") as im:
            layers.append(np.asarray(im, dtype=np.float64))
    xyz = np.stack(layers, axis=-1)
    valid = (xyz >= 0).all(-1)
    if (
        not valid.any()
        or not np.isfinite(xyz).all()
        or not (xyz[~valid] == -1).all()
        or meta["uuid"] != folder.name
        or meta["format"] != "tifxyz"
        or meta["scale"] != [0.25, 0.25]
        or not np.array_equal([xyz[valid].min(0), xyz[valid].max(0)], meta["bbox"])
    ):
        raise ValueError(f"Invalid geometry or metadata in {folder}")
    return xyz, valid


def compare_flat(xyz, valid, flat, mask):
    """Check all valid flat locations against native measured triangles.

    The demo is a Y graph on a step-4 XZ lattice. Float32 absolute scan
    coordinates can move boundary positions a small fraction of a voxel.
    Account for that when choosing either incident triangle at an edge.
    """
    z, x = np.indices(valid.shape)
    starts = xyz[valid][:, [2, 0]] - 4 * np.column_stack((z[valid], x[valid]))
    if (starts != starts[0]).any():
        raise ValueError("Unexpected measured XZ grid")
    rc = (flat[mask][:, [2, 0]] - starts[0]) / 4
    reference = flat[mask][:, 1]
    result = np.full(len(rc), np.inf)
    eps = 0.0003
    for ry, rx in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
        origin = np.floor(rc + eps).astype(int) + [ry, rx]
        r, c = origin.T
        s, t = (rc - origin).T
        use = (r >= 0) & (c >= 0) & (r < valid.shape[0] - 1) & (c < valid.shape[1] - 1)
        use &= (s >= -eps) & (t >= -eps) & (s <= 1 + eps) & (t <= 1 + eps)
        i, j = r[use], c[use]
        good = valid[i, j] & valid[i + 1, j] & valid[i, j + 1] & valid[i + 1, j + 1]
        k = np.flatnonzero(use)[good]
        i, j, s, t = i[good], j[good], s[k], t[k]
        a, b, d, e = xyz[i, j, 1], xyz[i, j + 1, 1], xyz[i + 1, j, 1], xyz[i + 1, j + 1, 1]
        surface = np.where(
            s + t <= 1, (1 - s - t) * a + t * b + s * d, (s + t - 1) * e + (1 - s) * b + (1 - t) * d
        )
        result[k] = np.minimum(result[k], np.abs(reference[k] - surface))
    if result.max() > 0.004:
        raise ValueError(f"Flattened point outside measured triangles, error {result.max()}")
    return float(result.max())


def run(root, output):
    data = Path(__file__).resolve().parents[1] / "data/demo"
    spec = json.loads((data / "source.json").read_text())
    with np.load(data / "mask.npz", allow_pickle=False) as pack:
        mask = pack["zyx"]
    with Image.open(data / "z9600.png") as im:
        section = np.array(im)
    for arr, name in [(mask, "mask_zyx"), (section, "xy")]:
        if hashlib.sha256(arr.tobytes()).hexdigest() != spec[name + "_sha256"]:
            raise ValueError(f"Demo data changed at {name}")
    report = json.loads((root / "report.json").read_text())
    if report["origin_zyx"] != spec["origin_zyx"] or report["axis"] != "y":
        raise ValueError("Run the PHerc0306B offline demo first")
    item = next((row for row in report["sheets"] if row["rank"] == 3), None)
    if not item or item["cells"] != 6097 or not item["mutual"] or "flat_grid" not in item:
        raise ValueError("Expected the paired example at rank 3 with --flatten")
    sheet = root / "sheet-0003"
    xyz, valid = grid(sheet / item["measured_grid"])
    flat, known = grid(sheet / item["flat_grid"])
    with Image.open(sheet / "support.png") as image:
        if not np.array_equal(valid, np.array(image) == 255):
            raise ValueError("Support differs from measured grid")
    zyx = xyz[valid, ::-1] - spec["origin_zyx"]
    if ((zyx < 0) | (zyx >= mask.shape)).any() or (zyx[:, [0, 2]] % 1 != 0).any():
        raise ValueError("Measured points outside the volume")
    z, y, x = zyx.astype(int).T
    if not mask[z, y, x].all():
        raise ValueError("Measured ray misses foreground")
    low, high = y.copy(), y.copy()
    for _ in range(10):
        low -= (low > 0) & (mask[z, np.maximum(low - 1, 0), x] > 0)
        high += (high < mask.shape[1] - 1) & (
            mask[z, np.minimum(high + 1, mask.shape[1] - 1), x] > 0
        )
    if (
        (low == 0).any()
        or (high == mask.shape[1] - 1).any()
        or (high - low >= 10).any()
        or not np.array_equal(low + high, 2 * zyx[:, 1])
    ):
        raise ValueError("Export does not match the foreground run midpoints")
    error = compare_flat(xyz, valid, flat, known)
    quads = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    if int(quads.sum()) != item["cells"]:
        raise ValueError("Wrong supported cell count")
    row = zyx[zyx[:, 0] == spec["xy_z"] - spec["origin_zyx"][0]]
    if not len(row):
        raise ValueError("The fixed CT section missed the chart")
    if output is not None:
        # Keep the original grayscale image on the left. Draw markers
        # only at the measured rays in the second copy, without bridging holes.
        base = Image.fromarray(section).convert("RGB")
        w, h = base.size
        canvas = Image.new("RGB", (2 * w + 4, h), (233, 233, 233))
        canvas.paste(base, (0, 0))
        canvas.paste(base, (w + 4, 0))
        canvas = canvas.resize((canvas.width * 2, h * 2), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(canvas)
        for _, yy, xx in row:
            cx, cy = 2 * (xx + w + 4) + 0.5, 2 * yy + 0.5
            draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(255, 177, 49))
        with output.open("xb") as f:
            canvas.save(f, format="PNG")
    return {
        "vertices": len(zyx),
        "cells": int(quads.sum()),
        "section_points": len(row),
        "flat_vertices": int(known.sum()),
        "maximum_depth_error": error,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.demo, args.out), indent=2))
