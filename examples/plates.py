"""Make the README figures from the entire predefined axial section set.

The base CT uses raw uint8 gray values. Trace colors, crop boxes and scales
are vector overlays on the comparisons. Surface images retain their own grids.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .cases import CASES
from .fetch import sha
from .reference import URLS
from .scan import section_rows

PAPER = "#F6F5F0"
INK = "#142525"
SUB = "#49615D"
TEAL = "#05675A"
DARK = "#152222"
COLORS = {
    "reference": "#FFE06E",
    "raster": "#FFA68A",
    "ranked": "#89D5FF",
    "paired": "#43FFBC",
    "flat": "#B4AAFF",
}
LABELS = {
    "reference": "Published surface",
    "raster": "Raster order",
    "ranked": "Ranked forest",
    "paired": "Paired forest",
}


@lru_cache(maxsize=32)
def face(size, kind="plain"):
    family = {
        "bold": "DejaVuSans-Bold.ttf",
        "plain": "DejaVuSans.ttf",
        "mono": "DejaVuSansMono.ttf",
        "serif": "DejaVuSerif.ttf",
    }[kind]
    try:
        return ImageFont.truetype(family, size)
    except OSError:
        return ImageFont.load_default(size=size)


def fit(image, width, height):
    k = min(width / image.width, height / image.height)
    return image.resize((round(k * image.width), round(k * image.height)), Image.Resampling.LANCZOS)


def paint(base, color, segments, offset, box, width, height):
    """Fixed viewport on the same scan. Lines have no inferred continuations."""
    x, y, x1, y1 = box
    scale = 3
    view = (
        base.crop(box)
        .resize((width * scale, height * scale), Image.Resampling.BICUBIC)
        .convert("RGB")
    )
    if len(segments):
        layer = Image.new("RGBA", view.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        p = (segments - np.asarray(offset) - [x, y] + 0.5) * np.array(
            [width * scale / (x1 - x), height * scale / (y1 - y)]
        ) - 0.5
        for line in p:
            draw.line([tuple(a) for a in line], fill=color, width=7)
        view.paste(layer, mask=layer.getchannel("A"))
    return view.resize((width, height), Image.Resampling.LANCZOS)


def drawplate(case, tag, z, row, segments, scan, texture, stats, save):
    board = Image.new("RGB", (1936, 1236), PAPER)
    pen = ImageDraw.Draw(board)

    def label(x, y, msg, size=24, font="plain", fill=INK, anchor="la"):
        pen.text((x, y), msg, font=face(size, font), fill=fill, anchor=anchor)

    off = np.array(case.start[::-1][:2])
    center = np.array(row["center_xy"]) - off
    wh = np.array([492, 326])
    corner = np.clip(center - wh // 2, 0, np.asarray(scan.size) - wh)
    box = tuple(map(int, [*corner, *(corner + wh)]))
    x0, y0 = corner + off
    label(44, 23, "SHEET FOREST     /     SURFACE CHECK", 21, "bold", TEAL)
    label(44, 53, f"{case.name}   /   {tag}", 43, "serif")
    label(1892, 28, f"Z {z:,}     ·     {case.microns:g} µm / voxel", 25, "mono", TEAL, "ra")
    label(1892, 72, f"Source volume  {case.volume}", 20, "mono", SUB, "ra")
    pen.line((44, 123, 1892, 123), fill="#C2CCC5", width=2)
    left, right = 44, 984
    label(left, 144, "Native CT    /    axial section", 25, "bold")
    label(right, 144, "Papyrus surface    /    paired fit", 25, "bold")
    for x, im in ((left, scan), (right, texture)):
        panel = fit(im, 908, 505)
        xbase = x + (908 - panel.width) // 2
        ybase = 190 + (505 - panel.height) // 2
        pen.rectangle((x, 190, x + 907, 694), fill=DARK)
        board.paste(panel, (xbase, ybase))
        ratio = panel.width / im.width
        if x == left:
            dest = np.rint(
                np.reshape(box, (2, 2)) * [ratio, panel.height / im.height] + [xbase, ybase]
            ).astype(int)
            pen.rectangle(list(dest.ravel()), outline=PAPER, width=2)
        pos = x + 15
        length = round(1000 * ratio / case.microns)
        pen.rectangle((pos, 647, pos + length + 109, 682), fill="#101C1C")
        pen.line((pos + 12, 664, pos + 12 + length, 664), fill="white", width=4)
        label(pos + length + 25, 652, "1 mm", 18, "bold", "white")
    label(
        left,
        706,
        f"Detail at X {x0:,}–{x0 + wh[0] - 1:,}   ·   Y {y0:,}–{y0 + wh[1] - 1:,}",
        22,
        "plain",
        SUB,
    )
    area = stats["area_voxels2"] * (case.microns * 0.001) ** 2
    label(
        right,
        706,
        f"Flattened grid    ·    {area:.1f} mm² measured    ·    holes in black",
        22,
        "plain",
        SUB,
    )
    for i, (key, name) in enumerate(LABELS.items()):
        x = 44 + i * 468
        label(x, 779, name, 24, "bold")
        im = paint(scan, COLORS[key], segments[key], off, box, 444, 294)
        board.paste(im, (x, 821))
        xi = x + 12
        pen.rectangle((xi, 834, xi + 35, 851), fill=DARK)
        pen.line((xi + 6, 842, xi + 29, 842), fill=COLORS[key], width=4)
        vals = row[key]
        title = (
            f"{vals['columns']:,} reference rays"
            if key == "reference"
            else f"{vals['depth_matches']:,} / {vals['shared_xy_rays']:,} match"
            if vals["shared_xy_rays"]
            else "No shared rays"
        )
        label(x, 1129, title, 21, "mono", TEAL if key == "paired" else INK)
    pen.line((44, 1176, 1892, 1176), fill="#C2CCC5", width=2)
    label(
        44,
        1190,
        f"Counts use the full section. A match lies within 3 voxels along {case.axis.upper()} of a reference crossing on the same ray. Blank overlays indicate missing coverage.",
        20,
        "plain",
        SUB,
    )
    board.save(save, quality=95, subsampling=0, optimize=True)
    return [int(x0), int(y0), int(wh[0]), int(wh[1])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    for k in ("sections", "scans", "flat", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    captions = {}
    for name in a.cases:
        case = CASES[name]
        for tag in URLS[name]:
            sub = a.sections / name / tag
            report = json.loads((sub / "section.json").read_text())
            stats = json.loads((a.flat / name / "report.json").read_text())["views"][tag]["export"]
            with Image.open(a.flat / name / tag / "center.png") as original:
                texture = original.copy()
            for z in section_rows(case):
                file = a.scans / name / f"z{z}.png"
                row = report["sections"][str(z)]
                if sha(file.read_bytes()) != row["source"]:
                    raise ValueError("Unexpected axial input")
                key = f"{name}-{tag}-z{z}"
                view = a.out / (key + ".jpg")
                with np.load(sub / f"z{z}.npz") as seen, Image.open(file) as scan:
                    box = drawplate(case, tag, z, row, seen, scan, texture, stats, view)
                captions[key] = {
                    "xywh": box,
                    "source": row["source"],
                    "sha256": sha(view.read_bytes()),
                }
                print(key, box, flush=True)
    (a.out / "plates.json").write_text(json.dumps(captions, indent=2) + "\n")


if __name__ == "__main__":
    main()
