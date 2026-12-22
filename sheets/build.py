"""Compile the local CPU tracer. No installer or runtime download."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "trace.cpp"
LIB = ROOT / ("forest.dylib" if sys.platform == "darwin" else "forest.so")
RECEIPT = ROOT / "build.json"


def digest(path: Path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
        return h.hexdigest()


def verify():
    if not RECEIPT.is_file() or not LIB.is_file():
        raise RuntimeError("Run python -m sheets.build from the package root")
    meta = json.loads(RECEIPT.read_text())
    if digest(SOURCE) != meta["source"] or digest(LIB) != meta["library"]:
        raise RuntimeError("Source or library changed. Run python -m sheets.build again")
    return meta


def compile_core():
    compiler = os.environ.get("CXX", "c++")
    flags = [
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-dynamiclib" if sys.platform == "darwin" else "-shared",
    ]
    compiler_id = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        out = Path(folder) / LIB.name
        subprocess.run([compiler, *flags, str(SOURCE), "-o", str(out)], check=True)
        meta = {
            "source": digest(SOURCE),
            "library": digest(out),
            "compiler": compiler_id,
            "flags": flags,
        }
        receipt = Path(folder) / RECEIPT.name
        receipt.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
        out.replace(LIB)
        receipt.replace(RECEIPT)
    return verify()


if __name__ == "__main__":
    print(json.dumps(compile_core(), indent=2))
