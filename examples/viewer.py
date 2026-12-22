"""Build the stand-alone, network-free section viewer."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .cases import CASES
from .fetch import sha
from .reference import URLS
from .scan import read_grid, section_rows
from .sections import section

CAVEATS = {
    "lines": "The reference winds through this box twice. One patch follows only one of those two branches.",
    "w074": "Coverage changes along the fold. The early section at Z 8,832 contains measurable disagreements.",
    "w00": "The two reconstructions choose different layers in part of this window. The paired output leaves a large gap.",
    "w058": "At Z 13,626 this patch misses the reported defect. The reference itself also crosses low-density space.",
    "w060": "Two similar windings run close together. The selected front only matches part of this reference.",
}


def inline(file, compact):
    if not compact:
        return "data:image/png;base64," + base64.b64encode(file.read_bytes()).decode()
    with io.BytesIO() as data, Image.open(file) as im:
        im.thumbnail((864, 864), Image.Resampling.LANCZOS)
        im.save(data, format="JPEG", quality=90, optimize=True)
        return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()


def assemble(args):
    groups = []
    pictures = {}
    for name in args.cases:
        case = CASES[name]
        dx, dy, _ = case.start[::-1]
        width, height, _ = np.subtract(case.stop, case.start)[::-1]
        for tag in URLS[name]:
            sub = args.sections / name / tag
            report = json.loads((sub / "section.json").read_text())
            stats = json.loads((args.flat / name / "report.json").read_text())["views"][tag]
            texture = args.flat / name / tag / "center.png"
            grid = read_grid(args.flat / name / (tag + ".tifxyz"))
            if sha(grid) != stats["pixels"]:
                raise ValueError("Flat geometry changed")
            ok = (grid >= 0).all(-1)
            uv = grid.copy()
            uv[..., :2] = np.moveaxis(np.indices(ok.shape)[::-1], 0, -1) * 4
            uv[~ok] = -1
            shape = stats["scan"]["shape"][::-1]
            pictures[tag] = inline(texture, args.compact)
            out = {
                "key": name,
                "name": case.name,
                "volume": case.volume,
                "tag": tag,
                "scale": case.microns,
                "axis": case.axis.upper(),
                "origin": [int(dx), int(dy)],
                "shape": [int(width), int(height)],
                "texture": shape,
                "area": round(stats["export"]["area_voxels2"] * (case.microns * 0.001) ** 2, 2),
                "strain": round(100 * stats["export"]["fraction_within_10pct"], 1),
                "note": CAVEATS[tag],
                "files": [],
            }
            for z in section_rows(case):
                status = report["sections"][str(z)]
                scan = args.scans / name / f"z{z}.png"
                if sha(scan.read_bytes()) != status["source"]:
                    raise ValueError("Unexpected axial input")
                key = f"{name}-{z}"
                if key not in pictures:
                    pictures[key] = inline(scan, args.compact)
                lines = {}
                summary = {}
                with np.load(sub / f"z{z}.npz") as seen:
                    for k, g in seen.items():
                        lines[k] = np.round(g - [dx, dy], 3).reshape(-1, 4).tolist()
                        summary[k] = [
                            status[k]["depth_matches"],
                            status[k]["shared_xy_rays"],
                            status[k]["other_depth"],
                        ]
                    mapped = section(uv, z).reshape(-1, 4)
                    if len(mapped) != len(lines["flat"]) or not np.array_equal(
                        section(grid, z), seen["flat"]
                    ):
                        raise ValueError("XY and UV curves do not correspond")
                out["files"].append(
                    {
                        "z": z,
                        "image": key,
                        "focus": np.subtract(status["center_xy"], [dx, dy]).tolist(),
                        "lines": lines,
                        "uv": np.round(mapped, 3).tolist(),
                        "reference_rays": status["reference"]["columns"],
                        "summary": summary,
                    }
                )
            groups.append(out)
    data = json.dumps(
        {"sets": groups, "images": pictures, "preview": args.compact},
        separators=(",", ":"),
        allow_nan=False,
    )
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    if template.count("__SHEET_DATA__") != 1:
        raise ValueError("Missing data marker")
    return template.replace("__SHEET_DATA__", data.replace("</", "<\\/"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    for k in ("sections", "scans", "flat", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument(
        "--compact", action="store_true", help="Reduced preview images for a small screen"
    )
    args = parser.parse_args()
    page = assemble(args)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(page)
    print(args.out.name, len(page), sha(page.encode()))


if __name__ == "__main__":
    main()
