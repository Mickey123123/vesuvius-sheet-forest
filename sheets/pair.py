"""Identify the same physical patch using a second, displaced ray grid."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .surface import Sheet


def with_neighbors(a):
    rows, cols = np.nonzero(a.quads)
    depth = a.depth
    nw = depth[rows, cols]
    ne = depth[rows, cols + 1]
    sw = depth[rows + 1, cols]
    se = depth[rows + 1, cols + 1]
    mid = (nw + ne + sw + se) * 0.25
    normal = unit(-(sw + se - nw - ne) / (2 * a.step), -(ne + se - nw - sw) / (2 * a.step))
    return rows, cols, mid, normal


def unit(dr, dc):
    n = np.column_stack((dr, dc, np.ones_like(dr)))
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def partner_index(forest, minimum):
    """Sort by column, then depth. A five-point stencil determines each normal."""
    width = forest.grid_shape[1]
    pieces = []
    for rank, rec in enumerate(forest.groups(minimum)):
        ix = np.flatnonzero(rec["internal"] == 15)
        if not len(ix):
            continue
        rays = rec["column"]
        steps = np.array([-width, width, -1, 1], np.int64)
        positions = rays[ix, None] + steps
        nb = np.searchsorted(rays, positions)
        if not np.array_equal(rays[nb], positions):
            raise RuntimeError("Inconsistent links within a chart")
        x = (rays % width) * forest.step + forest.phase[1]
        height = rec["midpoint"] * 0.5 + forest.origins[x]
        up, down, left, right = height[nb].T
        n = unit((up - down) / (2 * forest.step), (left - right) / (2 * forest.step))
        item = np.empty(len(ix), [("key", "i8"), ("rank", "i4"), ("normal", "f4", (3,))])
        item["key"] = rays[ix].astype("i8") * 65536 + rec["midpoint"][ix]
        item["rank"] = rank
        item["normal"] = n
        pieces.append(item)
    if not pieces:
        return None
    data = np.concatenate(pieces)
    return data[np.argsort(data["key"], kind="stable")]


@dataclass
class Pair:
    first: int
    second: int
    shared: int
    mutual: bool
    ambiguous: int
    verified: np.ndarray

    def restrict(self, sheet):
        """Keep only primary vertices surrounded by four verified quad centers."""
        if self.verified.shape != sheet.quads.shape:
            raise ValueError("Invalid quad mask for this chart")
        cells = self.verified
        core = np.zeros_like(sheet.depth, bool)
        if self.mutual:
            core[1:-1, 1:-1] = cells[:-1, :-1] & cells[1:, :-1] & cells[:-1, 1:] & cells[1:, 1:]
        return replace(sheet, depth=np.where(core, sheet.depth, np.nan))


def _voters(chart, index, forest):
    rows, cols, depth, n = with_neighbors(chart)
    votes = np.full(chart.quads.shape, -1, dtype=np.int32)
    if index is None or not len(rows):
        return votes
    r = rows + chart.origin[0]
    c = cols + chart.origin[1]
    width = forest.grid_shape[1]
    if np.any(r >= forest.grid_shape[0]) or np.any(c >= width):
        raise ValueError("Out-of-range secondary grid")
    x = c * forest.step + forest.phase[1]
    # The second grid has a ray at the exact center of this primary quad.
    key = (r * width + c) * 65536 + (depth - forest.origins[x]) * 2
    low = np.searchsorted(index["key"], key - 6)
    high = np.searchsorted(index["key"], key + 6, side="right")
    # Limit the numeric interval to this ray at the two depth boundaries.
    ray0 = (r * width + c) * 65536
    for s in range(int(np.max(high - low, initial=0))):
        take = low + s < high
        at = (low + s)[take]
        delta = index["key"][at] - ray0[take]
        agree = ((index["normal"][at] * n[take]).sum(1) >= 0.90) & (delta >= 0) & (delta < 65536)
        pos = np.flatnonzero(take)[agree]
        target = (rows[pos], cols[pos])
        votes[target] = np.where(votes[target] == -1, index["rank"][at[agree]], -2)
    return votes


def corroborate(first, second, minimum=4096):
    """Pair charts using measured positions only. Ambiguous voters abstain.

    Returns (primary Sheet, Pair) for each primary above the size threshold.
    All candidate pairs compete on the same primary quad centers. A tie goes
    to the larger chart, with root index as the final deterministic key.
    """
    half = first.step // 2
    if (
        first.shape != second.shape
        or first.step != second.step
        or first.step % 2
        or tuple(i + half for i in first.phase) != second.phase
        or not np.array_equal(first.origins, second.origins)
    ):
        raise ValueError("Expected equally sized grids offset by exactly half a stride")
    index = partner_index(second, minimum)
    n = len(second.order(minimum))
    best = np.zeros(n, dtype=np.int64)
    owner = np.full(n, -1, dtype=np.int64)
    matches = []
    for rank, records in enumerate(first.groups(minimum)):
        sheet = Sheet.from_runs(first, records)
        votes = _voters(sheet, index, second)
        freq = np.bincount(votes[votes >= 0], minlength=n)
        win = freq > best
        best[win] = freq[win]
        owner[win] = rank
        other = int(freq.argmax()) if n and freq.max() > 0 else -1
        mask = (votes == other) & (votes >= 0)
        matches.append(
            (sheet, Pair(rank, other, int(mask.sum()), False, int((votes == -2).sum()), mask))
        )
    for sheet, pair in matches:
        pair.mutual = pair.second >= 0 and int(owner[pair.second]) == pair.first
        yield sheet, pair
