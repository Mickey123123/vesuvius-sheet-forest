"""Evaluate the fixed public crops and retain all methods and cases.

The reference coordinates are never passed to the tracer. Their only role
is to identify, after tracing, the best available chart for each reference.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from sheets import build
from sheets.core import trace
from sheets.surface import Frame, Sheet

from .cases import CASES
from .fetch import array, commit, fetch, sha
from .reference import URLS, read_mesh

METHODS = {"ranked": 0, "raster": 0, "perturbed": 2}
MINIMUM = 4096


def vertices(xyz, case):
    frame = Frame(case.start, case.axis)
    a = frame.local(xyz)
    keep = np.isfinite(a).all(-1) & (xyz > 0).all(-1)
    dims = (np.asarray(case.stop) - case.start)[list(frame.axes)]
    inside = keep & np.all((a >= 0) & (a < dims), axis=-1)
    return a[inside]


def compare(chart, query):
    """Fixed ray depth comparison. The error is in full scan voxels."""
    depth, _ = chart.evaluate(query[:, :2])
    error = depth - query[:, 2]
    ok = np.isfinite(error)
    same = abs(error) <= 3
    return {
        "n": len(error),
        "covered": int(ok.sum()),
        "near": int(same.sum()),
        "within_one": int((abs(error) <= 1).sum()),
        "off_negative": int((abs(error + 12) <= 3).sum()),
        "off_positive": int((abs(error - 12) <= 3).sum()),
        "away": int((abs(error) >= 8).sum()),
        "residual_median": float(np.median(error[same])) if same.any() else None,
    }


def select(values):
    """Rank by absolute number of reference matches. No tuning of the fit."""
    return max(values, key=lambda t: (t[1]["near"], t[1]["within_one"], -t[0]))[0]


def save_winner(chart, case, where):
    xyz = Frame(case.start, case.axis)
    chart.save(where, xyz)
    actual = []
    for letter in "xyz":
        with Image.open(where / (letter + ".tif")) as image:
            actual.append(np.array(image))
    restored = np.stack(actual, -1)
    mask = np.isfinite(chart.depth)
    if not (
        np.all(restored[~mask] == -1)
        and np.array_equal(restored[mask], xyz.native(chart.positions())[mask])
    ):
        raise RuntimeError("Export did not match in-memory geometry")
    return sha(restored.tobytes())


def consistency(primary, second):
    m = primary.quads
    r, c = np.nonzero(m)
    uv = (np.column_stack((r, c)) + 0.5) * primary.step + primary.start
    base, n = primary.evaluate(uv)
    other, w = second.evaluate(uv)
    diff = np.abs(base - other)
    cos = np.sum(n * w, axis=1)
    keep = (cos >= 0.90) & (diff <= 3)
    return {
        "centers": len(r),
        "shared": int(np.isfinite(diff).sum()),
        "close": int(keep.sum()),
        "separate": int((diff >= 8).sum()),
        "p95": float(np.percentile(diff[keep], 95)) if keep.any() else None,
    }


def baseline(forest):
    """Measure multiplicity on the largest uncut connected component."""
    sizes = forest.sizes("component")
    if len(sizes) == 0:
        return {"runs": 0, "rays": 0, "ambiguous": 0, "max_depths": 0}
    rays = forest.records["column"][forest.records["component"] == sizes.argmax()]
    counts = np.bincount(rays)
    return {
        "runs": int(sizes.max()),
        "rays": int((counts > 0).sum()),
        "ambiguous": int((counts > 1).sum()),
        "max_depths": int(counts.max()),
    }


def measure(data, case, method, references, dest):
    offset = METHODS[method]
    before = time.monotonic()
    forest = trace(data, phase=(offset, offset), order=method)
    elapsed = time.monotonic() - before
    info = {
        "trace": forest.stats,
        "trace_seconds": round(elapsed, 4),
        "largest_connected": baseline(forest),
        "output_hash": sha(forest.records),
        "grids": [],
    }
    winners = {}
    best = {}
    for i, rec in enumerate(forest.groups(MINIMUM)):
        s = Sheet.from_runs(forest, rec)
        metrics = {k: compare(s, q) for k, q in references.items()}
        for name, val in metrics.items():
            score = (val["near"], val["within_one"], -i)
            if name not in best or score > best[name][0]:
                best[name] = score, s
        info["grids"].append(
            {
                "rank": i,
                "runs": len(rec),
                "exported": int(np.isfinite(s.depth).sum()),
                "quad_count": int(s.quads.sum()),
                "area_mm2": s.area(case.microns),
                "references": metrics,
            }
        )
    info["best"] = {}
    for key in references:
        if key not in best or best[key][0][0] == 0:
            info["best"][key] = None
            continue
        score, chart = best[key]
        i = select([(a["rank"], a["references"][key]) for a in info["grids"]])
        if i != -score[-1]:
            raise RuntimeError("Inconsistent match rank")
        digest = save_winner(chart, case, dest / method / (key + ".tifxyz"))
        info["best"][key] = {"rank": i, "pixels": digest}
        winners[key] = chart
        b = info["grids"][i]
        test = b["references"][key]
        print(
            case.name,
            method,
            key,
            i,
            test["near"],
            test["n"],
            test["covered"],
            test["away"],
            round(b["area_mm2"], 2),
            round(elapsed, 1),
            flush=True,
        )
    return info, winners


def one(name, root, cache, offline, pins):
    case = CASES[name]
    folder = root / name
    folder.mkdir(exist_ok=False, parents=True)
    bounds = cache / "masks" / name
    receipt = fetch(case, bounds, offline=offline, pins=pins)
    data = array(case, bounds, receipt)
    references = {
        tag: vertices(read_mesh(cache / "refs", name, tag, offline=offline), case)
        for tag in URLS[name]
    }
    if any(len(q) == 0 for q in references.values()):
        raise RuntimeError("No reference points in this window")
    report = {
        "build": build.verify(),
        "raw_mask": sha(data),
        "native_zyx": [case.start, case.stop],
        "axis": case.axis,
        "microns": case.microns,
        "minimum": MINIMUM,
        "methods": {},
    }
    winners = {}
    for method in METHODS:
        info, winners[method] = measure(data, case, method, references, folder)
        report["methods"][method] = info
        gc.collect()
    del data
    report["consistency"] = {}
    for tag in references:
        if tag in winners["ranked"] and tag in winners["perturbed"]:
            a, b = (winners[k][tag] for k in ("ranked", "perturbed"))
            report["consistency"][tag] = [consistency(a, b), consistency(b, a)]
    commit(folder / "report.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--pins", type=Path)
    args = parser.parse_args()
    for name in args.cases:
        ref = json.loads((args.pins / (name + ".json")).read_text()) if args.pins else None
        one(name, args.out, args.cache, args.offline, ref)


if __name__ == "__main__":
    main()
