"""Supplementary test on the unchanged point set using both lateral axes.

This is a sensitivity check on data already inspected. Each query may select
one grid. A second grid is never used to repair the first grid's holes.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from sheets.core import trace
from sheets.locate import locate
from sheets.pair import corroborate
from sheets.surface import Frame

from .cases import CASES
from .compare import MINIMUM, compare
from .fetch import array, fetch, sha
from .points import components, summary, write
from .reference import URLS, read_mesh


def options(name, mask, axis, report):
    first = trace(mask)
    other = trace(mask, phase=(2, 2), order="perturbed")
    if axis == CASES[name].axis:
        for key, f in (("ranked", first), ("perturbed", other)):
            if sha(f.records) != report["methods"][key]["output_hash"]:
                raise ValueError(f"{key} drift")
    groups = {"ranked": {}, "paired": {}}
    for chart, pair in corroborate(first, other, MINIMUM):
        groups["ranked"][pair.first] = chart
        if pair.mutual:
            groups["paired"][pair.first] = pair.restrict(chart)
    print(name, axis, first.stats["runs"], len(groups["ranked"]), len(groups["paired"]), flush=True)
    return groups


def one(name, cache, report_path):
    case = CASES[name]
    folder = cache / "masks" / name
    data = array(case, folder, fetch(case, folder, offline=True))
    report = json.loads((report_path / name / "report.json").read_text())
    if sha(data) != report["raw_mask"]:
        raise ValueError("Binary input changed")
    axes = [case.axis, "x" if case.axis == "y" else "y"]
    frames = [Frame(case.start, axis) for axis in axes]
    primary = options(name, data, axes[0], report)
    gc.collect()
    alt = options(name, np.ascontiguousarray(data.transpose(0, 2, 1)), axes[1], report)
    del data
    gc.collect()
    observations = []
    for tag in URLS[name]:
        source = read_mesh(cache / "refs", name, tag, offline=True)
        queries = list(components(source, case))
        anchors = frames[0].native(np.array([q for _, _, _, q, _ in queries]))
        for method in primary:
            group = [primary[method], alt[method]]
            locations = [frame.local(anchors) for frame in frames]
            found = [locate(g.items(), q, tolerance=9.0) for g, q in zip(group, locations)]
            for j, (comp, r, c, q, reference) in enumerate(queries):
                xyz = anchors[j]
                held = reference[np.sum((reference - q) ** 2, axis=1) > 96**2]
                measured = [None, None]
                votes = []
                for idx, (charts, sites) in enumerate(zip(group, locations)):
                    ranks, _ = found[idx]
                    rank = int(ranks[j])
                    if rank >= 0:
                        held_points = held if not idx else held[:, [0, 2, 1]]
                        measured[idx] = compare(charts[rank], held_points)
                    all_matches = []
                    for key, sheet in charts.items():
                        value, _ = sheet.evaluate(sites[j : j + 1, :2])
                        err = abs(float(value[0] - sites[j, 2]))
                        if err <= 9:
                            all_matches.append((err, key, float(value[0])))
                    votes.append(sorted(all_matches))
                for label in ("original", "orthogonal", "both"):
                    choice = (
                        0
                        if label == "original"
                        else 1
                        if label == "orthogonal"
                        else int(found[1][1][j] < found[0][1][j])
                    )
                    dist = found[choice][1][j]
                    for threshold in (1, 3, 5, 7, 9):
                        hit = bool(dist <= threshold)
                        metric = (
                            measured[choice]
                            if hit
                            else {"n": len(held), "covered": 0, "near": 0, "away": 0}
                        )
                        a, b = ([v for v in people if v[0] <= threshold] for people in votes)
                        observations.append(
                            {
                                "scan": case.name,
                                "reference": tag,
                                "component": comp,
                                "row": r,
                                "column": c,
                                "x": xyz[0],
                                "y": xyz[1],
                                "z": xyz[2],
                                "method": method,
                                "search": label,
                                "tolerance": threshold,
                                "axis": axes[choice] if hit else "",
                                "rank": int(found[choice][0][j]) if hit else -1,
                                "anchor_error": float(dist) if hit else "",
                                "original_candidates": len(a),
                                "other_candidates": len(b),
                                "n": metric["n"],
                                "covered": metric["covered"],
                                "near": metric["near"],
                                "away": metric["away"],
                            }
                        )
    return observations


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
        for t in summary(rows, ["scan", "reference", "method", "search", "tolerance"]):
            if t["tolerance"] == 3 and t["search"] == "both":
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
    write(
        args.out / "reference.csv",
        summary(data, ["scan", "reference", "method", "search", "tolerance"]),
    )


if __name__ == "__main__":
    main()
