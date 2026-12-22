"""Compare the public experiment directory with the release run, offline."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sheets.build import digest

ROOT = Path(__file__).resolve().parents[1]


def comparison(path):
    report = json.loads(path.read_text())
    report.pop("build")
    for record in report["methods"].values():
        record.pop("trace_seconds")
    return report


def path_for(root, cli, key):
    parts = Path(key).parts
    if parts[0] == "cli":
        _, case, rank, grid, axis = parts
        folder = cli / case / rank
        matches = list(folder.glob(f"SF-*-{grid}.tifxyz"))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one {grid} grid under {folder}")
        return matches[0] / axis
    if parts[0] == "data":
        return root / "demo-src" / parts[-1]
    return root / key


def check(root, cli, only=None):
    data = json.loads((ROOT / "evidence/replay.json").read_text())["items"]
    failed = []
    passed = Counter()
    for key, entry in data.items():
        group = key.split("/")[0]
        if only and group not in only:
            continue
        try:
            path = path_for(root, cli, key)
            if entry["mode"] == "bytes":
                valid = digest(path) == entry["sha256"]
            elif entry["mode"] == "excluding build and trace_seconds" and group == "trial":
                valid = comparison(path) == comparison(
                    ROOT / "evidence" / path.parent.name / "report.json"
                )
            else:
                raise ValueError("Unknown comparison policy")
            if not valid:
                raise ValueError("Output changed")
            passed[group] += 1
        except (OSError, ValueError, KeyError) as error:
            failed.append((key, str(error)))
    if failed:
        for name, reason in failed[:20]:
            print(name, reason)
        raise ValueError(f"{len(failed)} comparisons failed")
    if not passed:
        raise ValueError("No matching groups")
    print(", ".join(f"{group} {count}" for group, count in sorted(passed.items())))
    print(f"Verified {sum(passed.values())} comparisons")


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("work", type=Path)
    cmd.add_argument("--cli", type=Path, help="Directory with the CLI cases (defaults to work/cli)")
    cmd.add_argument(
        "--only",
        nargs="+",
        choices=[
            "axes",
            "cli",
            "data",
            "flat",
            "paired",
            "plates",
            "points",
            "scans",
            "sections",
            "trial",
            "viewer.html",
        ],
    )
    opts = cmd.parse_args()
    check(opts.work, opts.cli or opts.work / "cli", opts.only)
