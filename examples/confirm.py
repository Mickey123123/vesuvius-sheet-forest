"""Audit the automatic two-phase intersection on the fixed public examples.

Keep the primary rank elected in the original comparison, even if a different
chart would match more points after restriction.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np

from sheets.core import trace
from sheets.pair import corroborate
from sheets.surface import Sheet

from .cases import CASES
from .compare import MINIMUM, compare, save_winner, vertices
from .fetch import array, commit, fetch, sha
from .reference import URLS, read_mesh


def zones(depth, norm, other_depth, other_norm):
    a = other_depth - depth
    use = np.isfinite(a)
    similar = (np.abs(a) <= 3) & ((norm * other_norm).sum(-1) >= 0.90)
    return {
        "n": len(depth),
        "shared": int(use.sum()),
        "close": int(similar.sum()),
        "far": int((np.abs(a) >= 8).sum()),
        "p95": float(np.percentile(abs(a[use]), 95)) if use.any() else None,
    }


def separate(main, core, third):
    """Match the third reconstruction at full-chart cell centers.

    The partner choice never sees the core. The first and second phases are
    unchanged even when this test fails.
    """
    pairs = np.column_stack(np.where(main.quads))
    rc = main.start + (pairs + 0.5) * main.step
    include = core.quads[tuple(pairs.T)]
    d, n = main.evaluate(rc)
    best = None
    for i, rec in enumerate(third.groups(MINIMUM)):
        chart = Sheet.from_runs(third, rec)
        e, m = chart.evaluate(rc)
        a = zones(d, n, e, m)
        score = (a["close"], -i)
        if best is None or score > best[0]:
            best = (score, e, m)
    if not best or not best[0][0]:
        return None
    (_hits, num), e, m = best
    results = {"rank": -num}
    for key, mask in [("retained", include), ("removed", ~include)]:
        results[key] = zones(d[mask], n[mask], e[mask], m[mask])
    return results


def one(name, base, cache, output):
    case = CASES[name]
    d = cache / "masks" / name
    data = array(case, d, fetch(case, d, offline=True))
    control = json.loads((base / name / "report.json").read_text())
    if sha(data) != control["raw_mask"]:
        raise ValueError("Original data changed")
    result = output / name
    result.mkdir(exist_ok=False, parents=True)
    elected = {}
    for key in URLS[name]:
        winner = control["methods"]["ranked"]["best"][key]
        if winner:
            elected[key] = winner["rank"]
    first = trace(data)
    other = trace(data, phase=(2, 2), order="perturbed")
    for mode, c in (("ranked", first), ("perturbed", other)):
        if sha(c.records) != control["methods"][mode]["output_hash"]:
            raise ValueError("Original core result changed")
    report = {"info": [], "selected": {}}
    selected = {}
    total = 0
    for sheet, pair in corroborate(first, other, MINIMUM):
        core = pair.restrict(sheet)
        n = int(core.quads.sum())
        total += n
        record = {
            "rank": pair.first,
            "partner": pair.second,
            "shared": pair.shared,
            "mutual": pair.mutual,
            "ambiguous": pair.ambiguous,
            "base_cells": int(sheet.quads.sum()),
            "retained_cells": n,
            "retained_area": core.area(case.microns),
        }
        report["info"].append(record)
        for key, rank in elected.items():
            if rank != pair.first:
                continue
            query = vertices(read_mesh(cache / "refs", name, key, offline=True), case)
            prior = compare(sheet, query)
            if prior != control["methods"]["ranked"]["grids"][rank]["references"][key]:
                raise ValueError("Registered comparison changed")
            after = compare(core, query)
            save = save_winner(core, case, result / (key + ".tifxyz")) if n else None
            report["selected"][key] = {
                "pair": record,
                "original": prior,
                "retained": after,
                "pixels": save,
            }
            selected[key] = (sheet, core)
            print(
                name,
                key,
                "match",
                pair.first,
                pair.second,
                "mutual",
                pair.mutual,
                "cells",
                record["base_cells"],
                n,
                "near",
                prior["near"],
                after["near"],
                "far",
                prior["away"],
                after["away"],
                flush=True,
            )
    if selected.keys() != elected.keys():
        raise ValueError("Missing selected chart")
    del first, other
    gc.collect()
    print(name, "all", len(report["info"]), total, flush=True)
    for offset, mode in ((1, "perturbed"), (3, "ranked")):
        third = trace(data, phase=(offset, offset), order=mode)
        for tag, (a, b) in selected.items():
            x = separate(a, b, third)
            report["selected"][tag][f"phase{offset}"] = x
            print(name, tag, offset, x, flush=True)
        del third
        gc.collect()
    commit(result / "audit.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for name in args.cases:
        one(name, args.results, args.cache, args.out)


if __name__ == "__main__":
    main()
