"""What reconstruction does one known XYZ location select?

This follow-up on previously inspected data retains the original method choices.
All masks are traced before reference locations are considered. No anchor
is provided to the graph builder, partner test or flattening step.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from sheets.core import trace
from sheets.locate import locate
from sheets.pair import corroborate
from sheets.surface import Frame, Sheet

from .cases import CASES
from .compare import MINIMUM, compare
from .fetch import array, fetch, sha
from .reference import URLS, read_mesh


def components(mesh, case):
    frame = Frame(case.start, case.axis)
    size = (np.subtract(case.stop, case.start))[list(frame.axes)]
    p = frame.local(mesh)
    valid = np.all((p >= 0) & (p < size) & np.isfinite(p), axis=-1) & (mesh > 0).all(-1)
    g, _ = ndi.label(valid)
    sizes = np.bincount(g.ravel())[1:]
    for idx in np.argsort(-sizes, kind="stable"):
        if sizes[idx] < 100:
            continue
        coords = p[g == idx + 1]
        lower, upper = coords[:, :2].min(0), coords[:, :2].max(0)
        step = (upper - lower) / np.array([3, 4])
        points = np.minimum(
            np.floor((coords[:, :2] - lower) / np.maximum(step, 1e-8)).astype(int), [2, 3]
        )
        for r, c in np.ndindex(3, 4):
            group = coords[(points == [r, c]).all(1)]
            if len(group) < 32:
                continue
            centre = lower + step * np.array([r + 0.5, c + 0.5])
            index = np.argmin(np.sum((group[:, :2] - centre) ** 2, axis=1))
            yield int(idx + 1), r, c, group[index], coords


def one(name, cache, report_path):
    case = CASES[name]
    frame = Frame(case.start, case.axis)
    box = cache / "masks" / name
    data = array(case, box, fetch(case, box, offline=True))
    report = json.loads((report_path / name / "report.json").read_text())
    if sha(data) != report["raw_mask"]:
        raise ValueError("Binary input changed")

    def get(label, phase):
        forest = trace(data, order=label, phase=(phase, phase))
        if sha(forest.records) != report["methods"][label]["output_hash"]:
            raise ValueError("Extraction changed")
        return forest

    trial = get("raster", 0)
    raster = {i: Sheet.from_runs(trial, m) for i, m in enumerate(trial.groups(MINIMUM))}
    del trial
    gc.collect()
    first = get("ranked", 0)
    second = get("perturbed", 2)
    raw = {}
    final = {}
    for sheet, pair in corroborate(first, second, MINIMUM):
        raw[pair.first] = sheet
        if pair.mutual:
            final[pair.first] = pair.restrict(sheet)
    del first, second
    data = None
    gc.collect()
    methods = {"raster": raster, "ranked": raw, "paired": final}
    rows = []
    for tag in URLS[name]:
        source = read_mesh(cache / "refs", name, tag, offline=True)
        queries = list(components(source, case))
        anchors = np.array([q for _, _, _, q, _ in queries])
        if not len(anchors):
            raise ValueError("Missing query anchors")
        for method, sheets in methods.items():
            ranks, err = locate(sheets.items(), anchors)
            for (comp, r, c, q, reference), rank, d in zip(queries, ranks, err):
                x, y, z = frame.native(q)
                held = reference[np.sum((reference - q) ** 2, axis=1) > 96**2]
                measured = (
                    compare(sheets[rank], held)
                    if rank >= 0
                    else {
                        "n": len(held),
                        "covered": 0,
                        "near": 0,
                        "within_one": 0,
                        "off_negative": 0,
                        "off_positive": 0,
                        "away": 0,
                        "residual_median": None,
                    }
                )
                vals = {
                    k: measured[k]
                    for k in (
                        "n",
                        "covered",
                        "near",
                        "within_one",
                        "away",
                        "off_negative",
                        "off_positive",
                    )
                }
                rows.append(
                    dict(
                        scan=case.name,
                        reference=tag,
                        component=comp,
                        row=r,
                        column=c,
                        x=x,
                        y=y,
                        z=z,
                        method=method,
                        rank=int(rank),
                        anchor_error=float(d) if rank >= 0 else "",
                        **vals,
                    )
                )
    return rows


def summary(rows, group):
    table = {}
    for r in rows:
        key = tuple(r[k] for k in group)
        if key not in table:
            table[key] = {a: b for a, b in zip(group, key)}
            table[key].update(queries=0, hits=0, n=0, covered=0, near=0, away=0)
        totals = table[key]
        totals["queries"] += 1
        totals["hits"] += int(r["rank"] >= 0)
        for k in ("n", "covered", "near", "away"):
            totals[k] += r[k]
    for r in table.values():
        r["near_fraction"] = r["near"] / r["n"] if r["n"] else None
        r["away_fraction"] = r["away"] / r["n"] if r["n"] else None
        r["near_given_covered"] = r["near"] / r["covered"] if r["covered"] else None
    return list(table.values())


def write(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    for k in ("results", "cache", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    data = []
    for name in args.cases:
        rows = one(name, args.cache, args.results)
        write(args.out / (name + ".csv"), rows)
        data += rows
        for t in summary(rows, ["scan", "reference", "method"]):
            print(
                t["scan"],
                t["reference"],
                t["method"],
                t["hits"],
                t["queries"],
                round(t["near_fraction"], 4),
                round(t["away_fraction"], 4),
                flush=True,
            )
    write(args.out / "all.csv", data)
    for key, by in (
        ("reference", ["scan", "reference", "method"]),
        ("scan", ["scan", "method"]),
        ("component", ["scan", "reference", "component", "method"]),
    ):
        write(args.out / (key + ".csv"), summary(data, by))


if __name__ == "__main__":
    main()
