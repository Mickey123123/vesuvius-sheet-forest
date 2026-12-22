"""Direct CT checks of recovered and reference surface charts.

Only the sampled slices, small projections and input digests need to be retained.
The native scan is streamed one window at a time into memory.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from sheets.surface import Frame, Sheet

from .cases import CASES
from .compare import METHODS
from .fetch import commit, read_url, sha
from .reference import URLS


def volume_url(case):
    energy = "113" if case.microns > 9 else "116"
    return (
        f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{case.name}/"
        f"volumes/{case.volume}-{case.microns:.3f}um-1.2m-{energy}keV-masked.zarr/0"
    )


def native(case, workers=4, pins=None):
    if not 1 <= workers <= 12:
        raise ValueError("Choose 1 to 12 workers")
    base = volume_url(case)
    attr = read_url(base + "/.zarray")
    meta = json.loads(attr)
    if not (
        meta["chunks"] == [128] * 3
        and not meta["filters"]
        and meta["compressor"] is None
        and meta["dtype"] == "|u1"
        and meta["fill_value"] == 0
        and meta["order"] == "C"
        and meta["zarr_format"] == 2
        and meta["dimension_separator"] == "/"
        and all(0 <= a < b <= n for a, b, n in zip(case.start, case.stop, meta["shape"]))
    ):
        raise ValueError("Expected the native uncompressed level-zero scan")
    if pins and (pins["metadata"] != sha(attr) or pins["url"] != base):
        raise ValueError("Scan changed")
    lower = np.array(case.start)
    top = np.array(case.stop)
    data = np.empty(top - lower, "u1")
    keys = list(itertools.product(*(range(a // 128, (b + 127) // 128) for a, b in zip(lower, top))))

    def fill(key):
        k = "/".join(map(str, key))
        raw = read_url(base + "/" + k, missing=True)
        if raw and len(raw) != 128**3:
            raise ValueError(f"Truncated CT chunk {k}")
        receipt = [len(raw), sha(raw)]
        if pins and pins["chunks"].get(k) != receipt:
            raise ValueError(f"Source bytes changed at {k}")
        start = np.asarray(key) * 128
        a = np.maximum(start, lower)
        b = np.minimum(start + 128, top)
        src = tuple(slice(q, r) for q, r in zip(a - start, b - start))
        dest = tuple(slice(q, r) for q, r in zip(a - lower, b - lower))
        data[dest] = np.frombuffer(raw, "u1").reshape((128,) * 3)[src] if raw else 0
        return k, receipt

    with ThreadPoolExecutor(workers) as pool:
        chunks = dict(pool.map(fill, keys))
    result = {"url": base, "metadata": sha(attr), "chunks": chunks, "volume": sha(data)}
    if pins and result != pins:
        raise ValueError("CT inventory mismatch")
    return data, result


def read_grid(folder):
    xyz = []
    for a in "xyz":
        with Image.open(folder / (a + ".tif")) as image:
            xyz.append(np.array(image, dtype=np.float32))
    return np.stack(xyz, -1)


def as_sheet(grid, frame, phase):
    valid = (grid >= 0).all(-1)
    local = frame.local(grid)
    j, i = np.nonzero(valid)
    at = local[valid]
    origin = at[0, :2] - np.array([j[0], i[0]]) * 4
    if not np.all((origin - phase) % 4 == 0) or not np.array_equal(
        at[:, :2], origin + 4 * np.column_stack((j, i))
    ):
        raise ValueError("Expected a regular grid on the two non-depth axes")
    return Sheet(
        np.where(valid, local[..., 2], np.nan).astype("f"),
        4,
        (phase, phase),
        tuple(np.int32((origin - phase) / 4)),
        -1,
        len(j),
    )


def section_rows(case):
    lo, _, _ = case.start
    h = case.stop[0] - lo
    return sorted(
        {lo + (i * h) // 4 for i in [1, 2, 3]} | ({13626} if case.name == "PHerc1447" else set())
    )


def projections(case, sheet, scan, folder):
    """Native samples on the fitted graph, in the two original scan axes."""
    vol = scan.transpose(Frame(case.start, case.axis).axes)
    folder.mkdir(exist_ok=True, parents=True)
    mid = np.zeros(vol.shape[:2], "u1")
    peak = np.zeros_like(mid)
    known = np.zeros_like(mid, bool)
    depth = np.full(mid.shape, np.nan, "f")
    totals = np.zeros(25, np.float64)
    count = 0
    normal_offsets = np.arange(-12, 13)
    for row in range(0, len(mid), 96):
        ij = np.mgrid[row : min(row + 96, len(mid)), : mid.shape[1]].reshape(2, -1).T
        d, n = sheet.evaluate(ij)
        here = np.column_stack((ij, d))
        bounds = np.minimum(here, np.asarray(vol.shape) - 1 - here)
        use = np.all(bounds >= 12 * np.abs(n) + 1.0e-6, axis=1)
        here = here[use]
        n = n[use]
        if not len(n):
            continue
        ii = tuple(ij[use].T)
        depth[ii] = d[use]
        samples = np.empty((25, len(here)), "f")
        for index, o in enumerate(normal_offsets):
            samples[index] = map_coordinates(
                vol, (here + n * o).T, order=1, output="f", prefilter=False
            )
        good = (samples > 0).all(axis=0)
        known[ii] = good
        totals += samples[:, good].sum(axis=1, dtype=np.float64)
        count += int(good.sum())
        mid[ii] = np.rint(samples[11:14].mean(axis=0)).astype("u1")
        peak[ii] = np.rint(samples[9:16].max(axis=0)).astype("u1")
    for title, v in [("center", mid), ("peak", peak), ("valid", known.astype("u1") * 255)]:
        Image.fromarray(np.where(known, v, 0).astype("u1")).save(folder / (title + ".png"))
    np.savez_compressed(folder / "depth.npz", depth=depth)
    return {
        "pixels": count,
        "offsets": normal_offsets.tolist(),
        "means": (totals / max(count, 1)).tolist(),
        "images": {p.name: sha(p.read_bytes()) for p in folder.glob("*.png")},
    }


def one(name, inputs, out, workers, pins):
    case = CASES[name]
    mask = inputs / name
    report = json.loads((mask / "report.json").read_text())
    folder = out / name
    folder.mkdir(exist_ok=False, parents=True)
    ct, receipt = native(case, workers, pins)
    commit(folder / "scan.json", (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode())
    for z in section_rows(case):
        Image.fromarray(ct[z - case.start[0]]).save(folder / f"z{z}.png")
    frame = Frame(case.start, case.axis)
    profiles = {}
    for key in URLS[name]:
        profiles[key] = {}
        for mode, phase in METHODS.items():
            selected = report["methods"][mode]["best"][key]
            if not selected:
                continue
            grid = read_grid(mask / mode / (key + ".tifxyz"))
            if sha(grid) != selected["pixels"]:
                raise ValueError("Selected geometry changed")
            sheet = as_sheet(grid, frame, phase)
            profile = projections(case, sheet, ct, folder / key / mode)
            profiles[key][mode] = profile
            print(
                name,
                key,
                mode,
                profile["pixels"],
                np.round(profile["means"][8:17:2], 2),
                flush=True,
            )
    commit(folder / "profiles.json", (json.dumps(profiles, indent=2) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pins", type=Path)
    args = parser.parse_args()
    for name in args.cases:
        ref = json.loads((args.pins / (name + ".json")).read_text()) if args.pins else None
        one(name, args.results, args.out, args.workers, ref)


if __name__ == "__main__":
    main()
