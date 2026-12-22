"""Separate a native binary mask into candidate papyrus sheets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from . import build
from .core import trace
from .locate import locate
from .pair import corroborate
from .surface import Frame, Sheet


def parse_args(argv=None):
    command = argparse.ArgumentParser(description=__doc__)
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo", action="store_true", help="Use the included small PHerc0306B crop, offline"
    )
    source.add_argument(
        "--mask", type=Path, help="Local .npy binary volume in ZYX order. Nonzero means foreground."
    )
    source.add_argument(
        "--example",
        choices=("211", "306", "841", "1447"),
        help="Use a pinned public comparison instead of a local file.",
    )
    command.add_argument(
        "--cache", type=Path, default=Path("cache/masks"), help="Directory to cache public examples"
    )
    command.add_argument("--offline", action="store_true", help="Require an existing example cache")
    command.add_argument("--out", type=Path, required=True, help="New output directory")
    command.add_argument(
        "--axis", choices=list("xyz"), help="Depth axis. Defaults to y for a local file."
    )
    command.add_argument(
        "--origin-zyx",
        type=int,
        nargs=3,
        metavar=("Z", "Y", "X"),
        help="Native index of [0,0,0] in the input",
    )
    command.add_argument(
        "--microns", type=float, help="Optional isotropic voxel pitch in micrometers"
    )
    command.add_argument(
        "--step", type=int, default=4, help="Ray stride (1..16, even for paired mode)"
    )
    command.add_argument(
        "--minimum", type=int, default=4096, help="Minimum raw group size in sampled rays"
    )
    picks = command.add_mutually_exclusive_group()
    picks.add_argument(
        "--limit", type=int, help="Number of largest ranked primary groups to inspect (default 10)"
    )
    picks.add_argument(
        "--point-xyz",
        nargs=3,
        metavar=("X", "Y", "Z"),
        action="append",
        type=float,
        help="After tracing, keep only grids within three depth voxels of this point. Repeat for more.",
    )
    command.add_argument("--single", action="store_true", help="Omit the staggered second fit")
    command.add_argument(
        "--flatten",
        action="store_true",
        help="Write an additional metric-corrected grid where the fit passes",
    )
    args = command.parse_args(argv)
    if (args.example or args.demo) and any(
        value is not None for value in (args.origin_zyx, args.microns, args.axis)
    ):
        command.error("Each public example declares its own axis, origin and voxel pitch")
    if args.point_xyz and not np.isfinite(args.point_xyz).all():
        command.error("Expected finite XYZ locations")
    if args.point_xyz is None and args.limit is None:
        args.limit = 10
    if args.minimum < 1 or (args.limit is not None and args.limit < 1) or not 1 <= args.step <= 16:
        command.error("Use positive limits and a step of 1..16")
    if not args.single and args.step % 2:
        command.error("Paired mode requires an even step")
    if args.origin_zyx and min(args.origin_zyx) < 0:
        command.error("Native offsets must be nonnegative")
    if args.microns is not None and not (
        math.isfinite(args.microns) and 0 < args.microns <= 100000
    ):
        command.error("Use a positive finite voxel pitch in micrometers")
    if args.out.exists() or args.out.is_symlink():
        command.error("Choose a new output directory")
    return args


def inputs(args):
    if args.mask is not None:
        raw = np.load(args.mask, allow_pickle=False, mmap_mode="r")
        if (
            not isinstance(raw, np.ndarray)
            or raw.ndim != 3
            or raw.dtype not in (np.uint8, np.bool_)
        ):
            raise ValueError("Expected a ZYX .npy containing booleans or uint8 values")
        frame = Frame(tuple(args.origin_zyx or (0, 0, 0)), args.axis or "y")
        return (
            np.ascontiguousarray(raw.transpose(frame.axes)),
            frame,
            args.microns,
            {"source": "npy", "file_sha256": build.digest(args.mask)},
        )
    if args.demo:
        folder = Path(__file__).resolve().parents[1] / "data" / "demo"
        spec = json.loads((folder / "source.json").read_text())
        with np.load(folder / "mask.npz", allow_pickle=False) as archive:
            mask = archive["zyx"]
        frame = Frame(tuple(spec["origin_zyx"]), spec["axis"])
        if (
            list(mask.shape) != spec["shape_zyx"]
            or hashlib.sha256(mask).hexdigest() != spec["mask_zyx_sha256"]
        ):
            raise ValueError("Demo mask checksum mismatch")
        return (
            np.ascontiguousarray(mask.transpose(frame.axes)),
            frame,
            spec["microns"],
            {"source": spec["mask_source"], "volume": spec["volume"], "input": "demo"},
        )
    from examples.cases import CASES
    from examples.fetch import array, fetch

    name = args.example
    case = CASES[name]
    folder = args.cache / name
    path = Path(__file__).resolve().parents[1] / "data" / "masks" / (name + ".json")
    pins = json.loads(path.read_text())
    receipt = fetch(case, folder, offline=args.offline, pins=pins)
    data = array(case, folder, receipt)
    return (
        data,
        Frame(case.start, case.axis),
        case.microns,
        {"source": case.m7, "receipt_sha256": build.digest(path)},
    )


def _export(folder, rank, sheet, pair, frame, microns, flatten_enabled):
    target = folder / f"sheet-{rank:04d}"
    target.mkdir()
    raw = np.isfinite(sheet.depth)
    core = sheet if pair is None else pair.restrict(sheet)
    kept = np.isfinite(core.depth)
    status = np.where(kept, 255, np.where(raw, 100, 0)).astype("u1")
    Image.fromarray(status).save(target / "support.png")
    cells = int(core.quads.sum())
    record = {
        "rank": rank,
        "group": sheet.key,
        "vertices": sheet.count,
        "shape": list(sheet.depth.shape),
        "first_ray": sheet.start.tolist(),
        "candidate_cells": int(sheet.quads.sum()),
        "cells": cells,
        "partner": None if pair is None else pair.second,
        "mutual": None if pair is None else pair.mutual,
        "matching_centers": None if pair is None else pair.shared,
        "ambiguous": None if pair is None else pair.ambiguous,
        "area_voxels2": core.area(1000),
        "area_mm2": core.area(microns) if microns else None,
    }
    if cells:
        h = hashlib.sha256(np.where(kept, core.depth, -1).astype("<f4").tobytes())
        h.update(
            json.dumps(
                [
                    frame.axis,
                    list(frame.start),
                    core.start.tolist(),
                    core.step,
                    list(core.depth.shape),
                ]
            ).encode()
        )
        stem = f"SF-{h.hexdigest()[:14]}-{rank:04d}"
        record["measured_grid"] = f"{stem}-measured.tifxyz"
        core.save(target / record["measured_grid"], frame)
    if flatten_enabled and cells:
        from .flatten import flatten

        try:
            flat = flatten(core)
        except ValueError as exc:
            record["flatten"] = {"omitted": str(exc)}
        else:
            record["flat_grid"] = f"{stem}-flat.tifxyz"
            flat.save(target / record["flat_grid"], frame)
            record["flatten"] = flat.audit
    return record


def run(args, folder):
    data, frame, microns, source = inputs(args)
    source["mask_rcd_sha256"] = hashlib.sha256(data).hexdigest()
    a = trace(data, step=args.step)
    report = {
        "source": source,
        "axis": frame.axis,
        "origin_zyx": list(frame.start),
        "microns": microns,
        "shape_rcd": list(data.shape),
        "step": args.step,
        "minimum": args.minimum,
        "limit": args.limit,
        "primary": a.stats,
        "groups_considered": len(a.order(args.minimum)),
        "library_source": build.verify()["source"],
        "sheets": [],
    }
    if args.single:
        stream = ((Sheet.from_runs(a, r), None) for r in a.groups(args.minimum, args.limit))
    else:
        b = trace(data, step=args.step, phase=(args.step // 2,) * 2, order="perturbed")
        report["secondary"] = b.stats
        stream = corroborate(a, b, args.minimum)
    if args.point_xyz:
        charts = list(stream)
        candidates = ((i, s if p is None else p.restrict(s)) for i, (s, p) in enumerate(charts))
        ranks, deltas = locate(candidates, frame.local(args.point_xyz))
        report["queries"] = [
            {"xyz": q, "rank": int(t) if t >= 0 else None, "delta": float(d) if t >= 0 else None}
            for q, t, d in zip(args.point_xyz, ranks, deltas)
        ]
        chosen = ((int(i), charts[i]) for i in np.unique(ranks) if i >= 0)
        if (ranks < 0).any():
            print(f"{int((ranks < 0).sum())} of {len(ranks)} queries have no match within 3 voxels")
    else:
        from itertools import islice

        chosen = enumerate(islice(stream, args.limit))
    for rank, (sheet, pair) in chosen:
        item = _export(folder, rank, sheet, pair, frame, microns, args.flatten)
        report["sheets"].append(item)
        print(f"sheet-{rank:04d}   {item['cells']:,} / {item['candidate_cells']:,} cells")
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (folder / "index.csv").open("w", newline="") as out:
        fields = [
            "rank",
            "vertices",
            "candidate_cells",
            "cells",
            "area_voxels2",
            "area_mm2",
            "partner",
            "mutual",
            "matching_centers",
            "ambiguous",
            "measured_grid",
            "flat_grid",
        ]
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["sheets"])
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    (folder / "SHA256SUMS").write_text(
        "".join(f"{build.digest(p)}  {p.relative_to(folder).as_posix()}\n" for p in paths)
    )
    return report


def main(argv=None):
    args = parse_args(argv)
    build.verify()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        folder = Path(tmp) / "sheets"
        folder.mkdir()
        report = run(args, folder)
        if args.out.exists() or args.out.is_symlink():
            raise FileExistsError(args.out)
        folder.rename(args.out)
    print(f"{sum(s['cells'] > 0 for s in report['sheets'])} grids exported to {args.out}")
    return report


if __name__ == "__main__":
    main()
