"""Fetch only the published binary surface chunks needed for one fixed comparison.

A 404 is a storage-level fill value only if the service explicitly returns NoSuchKey.
Other errors stop the job. No holes are bridged in the tracing stage.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from numcodecs import blosc

from .cases import CASES

LOCAL = threading.local()
CHUNK = 192
blosc.set_nthreads(1)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_url(url, *, missing=False):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for attempt in range(5):
        try:
            response = LOCAL.session.get(url, timeout=(10, 45))
            if (
                missing
                and response.status_code == 404
                and b"<Code>NoSuchKey</Code>" in response.content
            ):
                return b""
            response.raise_for_status()
            if not response.content:
                raise OSError("Empty public response")
            return response.content
        except (requests.RequestException, OSError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def read_mask(body):
    if len(body) < 16 or int.from_bytes(body[4:8], "little") != CHUNK**3:
        raise ValueError("Unexpected compressed chunk header")
    a = np.frombuffer(blosc.decompress(body), dtype="u1")
    return a.reshape((CHUNK,) * 3)


def commit(path, body):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(body)
    Path(f.name).replace(path)


def keys(case):
    return list(
        itertools.product(
            *(
                range(lo // CHUNK, (hi + CHUNK - 1) // CHUNK)
                for lo, hi in zip(case.start, case.stop)
            )
        )
    )


def fetch(case, dest, workers=4, offline=False, pins=None):
    if not 1 <= workers <= 12:
        raise ValueError("Choose 1 to 12 download workers")
    dest.mkdir(exist_ok=True, parents=True)
    file = dest / "receipt.json"
    previous = json.loads(file.read_text()) if file.exists() else None
    if pins is not None and previous is not None and previous != pins:
        raise ValueError("Cache receipt differs from the requested snapshot")
    baseline = pins if pins is not None else previous
    if offline and baseline is None:
        raise ValueError("Offline use requires a checked manifest")
    meta_file = dest / ".zarray"
    if not meta_file.exists():
        if offline:
            raise FileNotFoundError(meta_file)
        commit(meta_file, read_url(case.m7 + "/.zarray"))
    meta = meta_file.read_bytes()
    item = json.loads(meta)
    if not (
        item["dtype"] == "|u1"
        and item["fill_value"] == 0
        and item["order"] == "C"
        and item["chunks"] == [CHUNK] * 3
        and item["compressor"]["id"] == "blosc"
        and not item["filters"]
        and item["zarr_format"] == 2
        and item.get("dimension_separator") == "/"
        and all(0 <= a < b <= n for a, b, n in zip(case.start, case.stop, item["shape"]))
    ):
        raise ValueError("This example requires the native binary M7 array")
    if baseline and (sha(meta) != baseline["metadata"] or baseline["url"] != case.m7):
        raise ValueError("Unexpected metadata")

    def transfer(key):
        rel = "/".join(map(str, key))
        path = dest / ("_".join(map(str, key)) + ".blosc")
        if path.exists():
            body = path.read_bytes()
            if not body and not baseline:
                if offline:
                    raise ValueError("Unverified missing chunk")
                body = read_url(case.m7 + "/" + rel, missing=True)
        else:
            if offline:
                raise FileNotFoundError(path)
            body = read_url(case.m7 + "/" + rel, missing=True)
        entry = [len(body), sha(body)]
        if baseline and entry != baseline["chunks"][rel]:
            raise ValueError("Unexpected source bytes at " + rel)
        if body:
            read_mask(body)
        if not path.exists() or path.stat().st_size != len(body):
            commit(path, body)
        return rel, entry

    with ThreadPoolExecutor(workers) as pool:
        chunks = dict(pool.map(transfer, keys(case)))
    receipt = {"url": case.m7, "metadata": sha(meta), "chunks": chunks}
    if baseline and receipt != baseline:
        raise ValueError("Mismatch in chunk inventory")
    if previous is None:
        commit(file, (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode())
    return receipt


def array(case, dest, receipt):
    # This array layout is chosen for the tracer, whose last axis is depth.
    axis = "zyx".index(case.axis)
    perm = tuple(i for i in range(3) if i != axis) + (axis,)
    data = np.zeros(tuple(case.stop[i] - case.start[i] for i in perm), "u1")
    for key in keys(case):
        blob = (dest / ("_".join(map(str, key)) + ".blosc")).read_bytes()
        if receipt["chunks"]["/".join(map(str, key))] != [len(blob), sha(blob)]:
            raise ValueError("Modified cache")
        if not blob:
            continue
        chunk = read_mask(blob)
        lo = np.array(key) * CHUNK
        a = np.maximum(case.start, lo)
        b = np.minimum(case.stop, lo + CHUNK)
        src = tuple(slice(i, j) for i, j in zip(a - lo, b - lo))
        dst = tuple(slice(a[i] - case.start[i], b[i] - case.start[i]) for i in perm)
        data[dst] = chunk[src].transpose(perm)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", choices=CASES)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--pins", type=Path)
    args = parser.parse_args()
    for name in args.cases:
        ref = json.loads((args.pins / (name + ".json")).read_text()) if args.pins else None
        row = fetch(CASES[name], args.cache / name, args.workers, args.offline, ref)
        sizes = [s[0] for s in row["chunks"].values()]
        print(
            name,
            len(sizes),
            "chunks",
            sum(sizes),
            "bytes",
            sizes.count(0),
            "fill chunks",
            flush=True,
        )


if __name__ == "__main__":
    main()
