"""Sample the unmodified CT on the selected intrinsic grids.

The same scan checksums and area definitions are used for all four examples.
All output positions require a complete quadrilateral and an observed profile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from sheets.flatten import distortion, flatten
from sheets.surface import Frame

from .cases import CASES
from .fetch import commit, sha
from .reference import URLS
from .scan import as_sheet, native, read_grid


def reconstruct(case, grid, ct, folder, step=4):
    p = Frame(case.start, case.axis).local(grid)
    nz = (grid >= 0).all(-1)
    entire = nz[:-1, :-1] & nz[1:, :-1] & nz[:-1, 1:] & nz[1:, 1:]
    vol = ct.transpose(Frame(case.start, case.axis).axes)
    out = np.zeros((*np.multiply(entire.shape, step), 3), np.uint8)
    means = np.zeros(25)
    for begin in range(0, len(entire), 12):
        i, j = np.where(entire[begin : begin + 12])
        if not len(i):
            continue
        i += begin
        a, b, c, d = p[i, j], p[i, j + 1], p[i + 1, j], p[i + 1, j + 1]
        ar, ac = np.mgrid[:step, :step].reshape(2, -1)
        u = ar[None, :, None] / step
        v = ac[None, :, None] / step
        q = (
            a[:, None, :]
            + u * (c - a)[:, None, :]
            + v * (b - a)[:, None, :]
            + u * v * (a - b - c + d)[:, None, :]
        )
        du = (c - a)[:, None, :] + v * (a - b - c + d)[:, None, :]
        dv = (b - a)[:, None, :] + u * (a - b - c + d)[:, None, :]
        n = np.cross(du, dv)
        size = np.linalg.norm(n, axis=-1, keepdims=True)
        n /= np.maximum(size, 1.0e-12)
        margin = np.minimum(q, np.asarray(vol.shape) - 1 - q)
        ok = (size[..., 0] > 1.0e-6) & (margin >= 12 * np.abs(n) + 1.0e-6).all(-1)
        r, k = np.nonzero(ok)
        q, n = q[ok], n[ok]
        if not len(q):
            continue
        sample = np.array(
            [
                map_coordinates(vol, (q + n * h).T, order=1, output="f", prefilter=False)
                for h in range(-12, 13)
            ]
        )
        use = (sample > 0).all(0)
        values = sample[:, use]
        means += values.sum(1, dtype=float)
        row = i[r[use]] * step + ar[k[use]]
        col = j[r[use]] * step + ac[k[use]]
        out[row, col, 0] = np.rint(values[11:14].mean(0)).astype(np.uint8)
        out[row, col, 1] = np.rint(values[9:16].max(0)).astype(np.uint8)
        out[row, col, 2] = 255
    folder.mkdir(exist_ok=False, parents=True)
    pixels = int(np.count_nonzero(out[..., 2]))
    if not pixels:
        raise ValueError("No complete native samples")
    for idx, tag in enumerate(("center", "peak", "valid")):
        Image.fromarray(out[..., idx]).save(folder / (tag + ".png"))
    return {
        "pixels": pixels,
        "shape": list(out.shape[:2]),
        "offsets": list(range(-12, 13)),
        "means": (means / pixels).tolist(),
        "raw_pixels": sha(out.tobytes()),
    }


def run(name, base, folder, workers):
    pins = Path(__file__).resolve().parents[1] / "data" / "scan" / (name + ".json")
    case = CASES[name]
    ct, receipt = native(case, workers, json.loads(pins.read_text()))
    root = folder / name
    root.mkdir(exist_ok=False, parents=True)
    report = {"input": receipt["volume"], "views": {}}
    frame = Frame(case.start, case.axis)
    for key in URLS[name]:
        source = base / name / (key + ".tifxyz")
        raw = read_grid(source)
        geometry = as_sheet(raw, frame, 0)
        result = flatten(geometry)
        path = root / (key + ".tifxyz")
        result.save(path, frame)
        restored = read_grid(path)
        v = (restored >= 0).all(-1)
        if not (np.array_equal(v, result.valid) and np.all(restored[~v] == -1)):
            raise ValueError("Export validity changed")
        delta = np.linalg.norm(frame.local(restored[v]) - result.grid[v], axis=-1)
        if delta.max() > 0.003:
            raise ValueError("Export coordinates changed")
        profile = reconstruct(case, restored, ct, root / key)
        report["views"][key] = {
            "audit": result.audit,
            "scan": profile,
            "export": distortion(restored, v, geometry.step),
            "pixels": sha(restored.tobytes()),
            "max_export_error": float(delta.max()),
        }
        print(
            name,
            key,
            profile["pixels"],
            result.audit["output"]["fraction_within_10pct"],
            flush=True,
        )
    commit(root / "report.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for name in args.cases:
        run(name, args.paired, args.out, args.workers)


if __name__ == "__main__":
    main()
