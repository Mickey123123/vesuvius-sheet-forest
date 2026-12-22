"""Choose a measured sheet at an XYZ point after automatic tracing."""

from __future__ import annotations

import numpy as np


def locate(charts, locations, tolerance=3.0):
    """Match one candidate per local RCD position.

    `charts` yields (rank, Sheet) pairs. The smallest absolute depth error
    wins. Identical errors favor the smaller rank. A missing ray cannot win.
    Returns ranks (-1 for no match) and absolute residuals (inf if absent).
    """
    query = np.asarray(locations, dtype=float)
    if query.ndim != 2 or query.shape[1] != 3 or not np.isfinite(query).all():
        raise ValueError("Supply finite positions with shape (n,3)")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected finite nonnegative tolerance")
    selected = np.full(len(query), -1, dtype=np.int64)
    current = np.full(len(query), np.inf)
    for rank, sheet in charts:
        depth, _ = sheet.evaluate(query[:, :2])
        err = abs(depth - query[:, 2])
        take = (err <= tolerance) & ((err < current) | ((err == current) & (rank < selected)))
        selected[take] = rank
        current[take] = err[take]
    return selected, current
