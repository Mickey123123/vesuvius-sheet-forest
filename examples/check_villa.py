"""Cross-check every grid and every complete cell with the official vc_reader."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def check(path, tifxyz):
    with (path / "meta.json").open() as f:
        doc = json.load(f)
    grid = tifxyz.read(path)
    q = []
    for axis in "xyz":
        with Image.open(path / (axis + ".tif")) as image:
            q.append(np.array(image))
    a = np.stack(q, -1)
    valid = (a >= 0).all(-1)
    np.testing.assert_array_equal(grid.valid, valid)
    np.testing.assert_array_equal(grid.xyz, a)
    np.testing.assert_allclose(grid.scale, doc["scale"][::-1], rtol=1.0e-6, atol=0.0)
    if (
        grid.uuid != doc["uuid"]
        or doc["uuid"] != path.name
        or tuple(tifxyz.stored_shape(path)) != valid.shape
    ):
        raise ValueError(f"Incorrect identity or shape in {path.name}")
    use = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    i, j = np.where(use)
    r = i.astype("f")[:, None] + 0.5
    c = j.astype("f")[:, None] + 0.5
    sample, ok = grid.points_at(r, c, interpolation="linear")
    expected = (a[i, j].astype("d") + a[i + 1, j] + a[i, j + 1] + a[i + 1, j + 1]) * 0.25
    err = abs(expected - sample[:, 0])
    if not ok.all() or not len(i) or not np.isfinite(err).all() or err.max() > 0.003:
        raise ValueError(f"Interpolation changed in {path.name}")
    return {
        "vertices": int(valid.sum()),
        "cells": int(use.sum()),
        "max_abs_coord_error": float(err.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from vc_reader import tifxyz

    items = {}
    for path in sorted(args.directory.rglob("*.tifxyz")):
        if path.is_dir():
            items[path.relative_to(args.directory).as_posix()] = check(path, tifxyz)
    if not items:
        raise ValueError("No grids in the requested directory")
    record = {
        "grids": len(items),
        "cells": sum(x["cells"] for x in items.values()),
        "vertices": sum(x["vertices"] for x in items.values()),
        "largest_error": max(x["max_abs_coord_error"] for x in items.values()),
    }
    print(json.dumps(record))
    with args.out.open("x") as f:
        json.dump({**record, "files": items}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
