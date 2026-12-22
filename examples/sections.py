"""Axial sections through public reference meshes and unedited automatic outputs.

All coordinates are in native voxels. Intersect each supported triangle with
the specified plane separately. Do not join endpoints across missing cells.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from sheets.surface import Frame

from .cases import CASES
from .compare import compare
from .fetch import commit, sha
from .reference import URLS, read_mesh
from .scan import as_sheet, read_grid, section_rows


def section(grid, z):
    """Return unoriented XY segments. Half-open convention includes lower Z."""
    a, b, c, d = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    valid = (grid >= 0).all(-1) & np.isfinite(grid).all(-1)
    keep = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1] & valid[1:, 1:]
    zz = [p[..., 2] for p in (a, b, c, d)]
    keep &= (np.minimum.reduce(zz) <= z) & (np.maximum.reduce(zz) > z)
    a, b, c, d = [p[keep].astype(float) for p in (a, b, c, d)]
    p = np.stack((np.vstack((a, d)), np.vstack((b, c)), np.vstack((c, b))), 1)
    q = np.roll(p, -1, axis=1)
    cross = (p[..., 2] <= z) != (q[..., 2] <= z)
    p, q = p[cross], q[cross]
    weight = (z - p[:, 2]) / (q[:, 2] - p[:, 2])
    xy = p[:, :2] + (q[:, :2] - p[:, :2]) * weight[:, None]
    lines = xy.reshape(-1, 2, 2)
    return lines[np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) > 1.0e-8]


def stations(lines, case):
    """Sample at integer lateral coordinates. Keep every reference crossing."""
    axis = "xy".index(case.axis)
    lateral = 1 - axis
    lo = case.start[::-1]
    hi = case.stop[::-1]
    samples = []
    for a, b in lines:
        if b[lateral] < a[lateral]:
            a, b = b, a
        span = b[lateral] - a[lateral]
        first = max(lo[lateral], int(np.ceil(a[lateral])))
        last = min(hi[lateral], int(np.ceil(b[lateral])))
        if first >= last or span <= 1e-10:
            continue
        r = np.arange(first, last)
        vals = a[axis] + (b[axis] - a[axis]) * (r - a[lateral]) / span
        ok = (vals >= lo[axis]) & (vals < hi[axis])
        if ok.any():
            samples.append(np.column_stack((r[ok], vals[ok])))
    if not samples:
        return np.empty((0, 2))
    arr = np.vstack(samples)
    ordered = arr[np.lexsort((arr[:, 1], arr[:, 0]))]
    nonduplicate = np.any(abs(np.diff(ordered, axis=0)) > 1.0e-6, axis=1)
    return ordered[np.r_[True, nonduplicate]]


def distances(input_points, reference):
    result = np.full(len(input_points), np.inf)
    if not len(input_points) or not len(reference):
        return result
    u, v = input_points.T
    left = np.searchsorted(reference[:, 0], u)
    right = np.searchsorted(reference[:, 0], u, side="right")
    for d in range(int(np.max(right - left))):
        use = left + d < right
        delta = abs(reference[left[use] + d, 1] - v[use])
        result[use] = np.minimum(result[use], delta)
    return result


def view_center(data, case, tag, z):
    if (case.name, tag, z) == ("PHerc1447", "w058", 13626):
        return (4656, 3713), "issue-3076"
    original = data["reference"]
    paired = data["paired"]
    matched = paired[distances(paired, original) <= 3]
    for key, points in (
        ("matched", matched),
        ("paired", paired),
        ("reference", original),
        ("ranked", data["ranked"]),
    ):
        if len(points):
            col, dep = points[len(points) // 2]
            point = (col, dep) if case.axis == "y" else (dep, col)
            return tuple(map(int, np.rint(point))), key
    return tuple(map(int, (np.add(case.start, case.stop) // 2)[::-1][:2])), "box"


def probe(data, case, image, common):
    axis = "xy".index(case.axis)
    shift = np.array(case.start[::-1][:2])
    pts = data[:, ::-1] if axis == 0 else data
    offsets = np.array([-12, -1, 0, 1, 12])
    p = pts[:, None, :] - shift
    xyz = p + np.eye(2)[axis][None, None] * offsets[None, :, None]
    ok = ((xyz >= 0) & (xyz < np.asarray(image.shape[::-1]) - 1)).all((1, 2))
    raw = ndi.map_coordinates(
        image, xyz[..., ::-1].transpose(2, 0, 1), order=1, output="d", prefilter=False
    )
    ok &= (raw > 0).all(1)
    out = {}
    for name, subset in [("all", ok), ("common", ok & np.isin(data[:, 0], common))]:
        a = raw[subset]
        out[name] = {"n": len(a), "stations": int(np.unique(data[subset, 0]).size)}
        if not len(a):
            continue
        mid = a[:, 1:4].mean(1)
        out[name].update(
            {
                "median": float(np.median(mid)),
                "above_85": int((mid >= 85).sum()),
                "under_50": int((mid < 50).sum()),
                "middle_minus_flanks": float(np.median(mid - 0.5 * (a[:, 0] + a[:, 4]))),
                "offset_means": a.mean(0).tolist(),
            }
        )
    return out


def islands(mesh, case, grids):
    f = Frame(case.start, case.axis)
    size = (np.subtract(case.stop, case.start))[list(f.axes)]
    p = f.local(mesh)
    valid = np.all((p >= 0) & (p < size) & np.isfinite(p), axis=-1) & (mesh > 0).all(-1)
    g, total = ndi.label(valid)
    sizes = np.bincount(g.ravel())[1:]
    result = []
    for idx in np.argsort(-sizes, kind="stable"):
        points = p[g == idx + 1]
        record = {
            "id": int(idx + 1),
            "size": len(points),
            "median_xyz": np.median(f.native(points), 0).tolist(),
            "comparisons": {},
        }
        for name, grid in grids.items():
            record["comparisons"][name] = compare(as_sheet(grid, f, 0), points)
        result.append(record)
    assert total == len(result)
    return result


def one(name, case, tag, args):
    folder = args.out / name / tag
    folder.mkdir(exist_ok=False, parents=True)
    suffix = tag + ".tifxyz"
    ref = read_mesh(args.cache / "refs", name, tag, offline=True)
    primary = json.loads((args.results / name / "report.json").read_text())
    matches = json.loads((args.paired / name / "audit.json").read_text())
    inputs = {k: read_grid(args.results / name / k / suffix) for k in ("raster", "ranked")}
    inputs["paired"] = read_grid(args.paired / name / suffix)
    for k, data in inputs.items():
        check = matches["selected"][tag] if k == "paired" else primary["methods"][k]["best"][tag]
        if check["pixels"] != sha(data.tobytes()):
            raise ValueError(f"{name} {tag} {k} changed")
    result = {"components": islands(ref, case, inputs), "sections": {}}
    inputs = {"reference": ref, **inputs}
    if args.flat:
        inputs["flat"] = read_grid(args.flat / name / suffix)
    for z in section_rows(case):
        seg = {k: section(data, z) for k, data in inputs.items()}
        points = {k: stations(s, case) for k, s in seg.items()}
        shared = sorted(
            set.intersection(
                *(set(points[k][:, 0]) for k in ("reference", "raster", "ranked", "paired"))
            )
        )
        center, reason = view_center(points, case, tag, z)
        file = args.scans / name / f"z{z}.png"
        with Image.open(file) as im:
            origin = np.asarray(im)
        if origin.shape != tuple(np.subtract(case.stop, case.start)[1:]):
            raise ValueError("Section does not match the scan window")
        record = {
            "center_xy": center,
            "reason": reason,
            "source": sha(file.read_bytes()),
            "common_columns": len(shared),
        }
        for key, p in points.items():
            diff = distances(p, points["reference"])
            record[key] = {
                "segments": len(seg[key]),
                "columns": len(np.unique(p[:, 0])),
                "depth_matches": int((diff <= 3).sum()),
                "shared_xy_rays": int(np.isfinite(diff).sum()),
                "other_depth": int((np.isfinite(diff) & (diff >= 8)).sum()),
                "intensity": probe(p, case, origin, shared),
            }
        result["sections"][str(z)] = record
        np.savez_compressed(folder / f"z{z}.npz", **seg)
        print(
            name, tag, z, center, reason, [record[k]["depth_matches"] for k in inputs], flush=True
        )
    commit(folder / "section.json", (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    for key in ("results", "scans", "cache", "paired", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--flat", type=Path)
    args = parser.parse_args()
    for name in args.cases:
        for tag in URLS[name]:
            one(name, CASES[name], tag, args)


if __name__ == "__main__":
    main()
