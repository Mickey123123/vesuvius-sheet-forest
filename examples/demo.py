"""Extract a small offline practice volume from the versioned public example."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sheets.surface import Frame

from .cases import CASES
from .fetch import array, fetch, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--scans", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    case = CASES["306"]
    data = Path(__file__).resolve().parents[1] / "data"
    mask = args.cache / "306"
    pins = json.loads((data / "masks" / "306.json").read_text())
    block = array(case, mask, fetch(case, mask, offline=True, pins=pins))
    zyx = block.transpose(np.argsort(Frame(case.start, case.axis).axes))
    lower = (9456, 2460, 4224)
    shape = (288, 344, 384)
    d = np.subtract(lower, case.start)
    crop = tuple(slice(s, s + n) for s, n in zip(d, shape))
    small = np.ascontiguousarray(zyx[crop] != 0, dtype=np.uint8)
    if small.shape != shape:
        raise ValueError("Check window")
    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(out / "mask.npz", zyx=small)
    section = args.scans / "306" / "z9600.png"
    with Image.open(section) as xy:
        raw = np.array(xy)[crop[1:]]
    Image.fromarray(raw).save(out / "z9600.png")
    meta = {
        "volume": case.volume,
        "name": case.name,
        "microns": case.microns,
        "axis": case.axis,
        "origin_zyx": lower,
        "shape_zyx": shape,
        "mask_zyx_sha256": sha(small),
        "xy_z": 9600,
        "xy_sha256": sha(raw.tobytes()),
        "mask_source": case.m7,
        "foreground": int(small.sum()),
    }
    (out / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
