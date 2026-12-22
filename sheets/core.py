"""One record per observed, unclipped short run. No smoothing or interpolation."""

from __future__ import annotations

import ctypes as C
import operator
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import build

RECORD = np.dtype(
    [
        ("column", "=i4"),
        ("group", "=i4"),
        ("component", "=i4"),
        ("midpoint", "=u2"),
        ("radius", "u1"),
        ("width", "u1"),
        ("eligible", "u1"),
        ("internal", "u1"),
        ("exceptional", "u1"),
        ("pad", "u1"),
    ]
)
COUNTERS = (
    "runs",
    "horizontal",
    "vertical",
    "boundary",
    "redundant",
    "joined",
    "conflicts",
    "groups",
)


@lru_cache(maxsize=1)
def _load():
    build.verify()
    lib = C.CDLL(str(build.LIB))
    lib.sf_trace.argtypes = [C.c_void_p] * 2 + [C.c_int] * 8 + [C.POINTER(C.c_void_p), C.c_void_p]
    lib.sf_trace.restype = C.c_int
    lib.sf_free.argtypes = [C.c_void_p]
    lib.sf_free.restype = None
    return lib


@dataclass(frozen=True)
class Forest:
    shape: tuple[int, int, int]
    step: int
    phase: tuple[int, int]
    origins: np.ndarray
    records: np.ndarray
    stats: dict

    @property
    def grid_shape(self):
        return tuple((n - 1 - p) // self.step + 1 for n, p in zip(self.shape, self.phase))

    def indices(self, records):
        row, col = np.divmod(records["column"], self.grid_shape[1])
        return row * self.step + self.phase[0], col * self.step + self.phase[1]

    def coordinates(self, records):
        """Positions in (row, column, depth) space, including optional column origins."""
        row, col = self.indices(records)
        return np.column_stack((row, col, self.origins[col] + records["midpoint"] * 0.5))

    def sizes(self, kind="group"):
        if kind not in {"group", "component"}:
            raise ValueError("Expected group or component")
        return np.bincount(self.records[kind], minlength=len(self.records))

    def order(self, minimum=4096, kind="group"):
        """Largest first. Ties go to the lower root index."""
        if minimum < 1:
            raise ValueError("Expected a positive minimum")
        counts = self.sizes(kind)
        ids = np.flatnonzero(counts >= minimum)
        return ids[np.argsort(-counts[ids], kind="stable")]

    def groups(self, minimum=4096, limit=None):
        """Yield chart records in raster order with no repeated columns."""
        if limit is not None and limit < 0:
            raise ValueError("Expected a nonnegative chart limit")
        ids = self.order(minimum)[:limit]
        if not len(ids):
            return
        take = np.zeros(len(self.records), bool)
        take[ids] = True
        data = self.records[take[self.records["group"]]]
        sorted_data = data[np.argsort(data["group"], kind="stable")]
        del data
        start = np.searchsorted(sorted_data["group"], ids)
        stop = np.searchsorted(sorted_data["group"], ids, side="right")
        for a, b in zip(start, stop):
            part = sorted_data[a:b]
            if np.any(np.diff(part["column"]) <= 0):
                raise RuntimeError("Two runs on one chart ray")
            yield part


def trace(mask, *, step=4, phase=(0, 0), origins=None, order="ranked"):
    """Trace a C-order uint8 or boolean [rows,columns,depth] binary mask.

    Every nonzero value is foreground. For a varying native lower bound pass
    one integer depth origin per column. Argument phase is (row, column).
    Alternative order 'perturbed' changes ties and the local penalty. 'raster'
    scans in storage order, with the same one-depth constraint.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 3 or mask.dtype not in (np.uint8, np.bool_):
        raise ValueError("Expected a uint8 or boolean [rows,columns,depth] array")
    data = np.ascontiguousarray(mask)
    h, w, d = data.shape
    step = operator.index(step)
    if len(phase) != 2:
        raise ValueError("Phase must contain two integer offsets")
    rz, rx = map(operator.index, phase)
    if not (
        1 <= step <= 16 and 0 <= rz < min(h, step) and 0 <= rx < min(w, step) and 3 <= d <= 32767
    ):
        raise ValueError("Incompatible phase, stride or volume shape")
    if w * h > 1_000_000_000 or data.size > 50_000_000_000:
        raise ValueError("Split the input into smaller volumes")
    if order not in ("ranked", "perturbed", "raster"):
        raise ValueError("Unknown merge order")
    if origins is None:
        offsets = np.zeros(w, dtype=np.int32)
    else:
        a = np.asarray(origins)
        if (
            a.shape != (w,)
            or a.dtype.kind not in "iu"
            or int(a.min()) < -100_000_000
            or int(a.max()) > 100_000_000
        ):
            raise ValueError("Expected bounded integer depth origins, one per column")
        offsets = np.array(a, dtype=np.int32, copy=True, order="C")
    if RECORD.itemsize != 20:
        raise RuntimeError("Unsupported binary layout")
    stats = np.zeros(len(COUNTERS), dtype=np.uint64)
    lib = _load()
    result = C.c_void_p()
    status = lib.sf_trace(
        data.ctypes.data,
        offsets.ctypes.data,
        h,
        w,
        d,
        rz,
        rx,
        int(order == "perturbed"),
        int(order == "raster"),
        step,
        C.byref(result),
        stats.ctypes.data,
    )
    if status in (-3, -20):
        raise MemoryError("Use a smaller window or a larger grid stride")
    if status != 0:
        raise RuntimeError(f"Native trace failed with status {status}")
    n = int(stats[0])
    try:
        if n and not result.value:
            raise RuntimeError("No native result buffer")
        if n:
            buf = (C.c_char * (n * RECORD.itemsize)).from_address(result.value)
            records = np.frombuffer(buf, dtype=RECORD).copy()
        else:
            records = np.empty(0, dtype=RECORD)
    finally:
        lib.sf_free(result)
    counts = dict(zip(COUNTERS, map(int, stats)))
    if counts["groups"] != n - counts["joined"]:
        raise RuntimeError("Inconsistent edge counts")
    return Forest(data.shape, step, (rz, rx), offsets, records, counts)
