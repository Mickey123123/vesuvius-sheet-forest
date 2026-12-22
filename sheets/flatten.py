"""Reduce metric distortion while preserving the original graph and its cuts.

The fit estimates a planar map. It never changes an observed 3D vertex.
The inverse samples only complete source cells. It leaves holes explicit.
"""

from __future__ import annotations

import ctypes as C
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .core import _load
from .surface import write_grid


def _metric(sheet, stride):
    """Positive square root of the local graph metric, in column/row order."""
    d = sheet.depth.astype(np.float64)
    cell = sheet.quads
    nw, ne, sw, se = d[:-1, :-1], d[:-1, 1:], d[1:, :-1], d[1:, 1:]
    sx = (ne - nw + se - sw) / (2 * sheet.step)
    sy = (sw - nw + se - ne) / (2 * sheet.step)
    # Downweight folds in the metric solve only. Audit the entire output.
    usable = cell & (np.maximum(np.abs(sx), np.abs(sy)) <= 2.5)
    sigma = stride * 0.57

    def blur(a):
        return gaussian_filter(a, sigma, mode="constant")

    support = blur(usable.astype(float))

    def mean(a):
        return blur(np.where(usable, a, 0.0)) / np.maximum(support, 1e-10)

    a, b, d = 1 + mean(sx * sx), mean(sx * sy), 1 + mean(sy * sy)
    det = np.sqrt(np.maximum(1, a * d - b * b))
    den = np.sqrt(a + d + 2 * det)
    return np.stack(((a + det) / den, b / den, b / den, (d + det) / den, support), axis=0)


def _plan(sheet, stride, iterations):
    """Alternating rotation and sparse least-squares solves on a control grid."""
    h, w = sheet.depth.shape
    rows, cols = np.mgrid[0 : h + stride - 1 : stride, 0 : w + stride - 1 : stride]
    ref = np.column_stack((cols.ravel(), rows.ravel())).astype(float)
    sample = ref[:, ::-1].T - 0.5
    fields = _metric(sheet, stride)
    target = np.stack([map_coordinates(f, sample, order=1, mode="nearest") for f in fields], 1)
    confidence = target[:, 4]
    metric = target[:, :4].reshape(-1, 2, 2)
    ids = np.arange(len(ref)).reshape(rows.shape)
    p = np.concatenate([a.ravel() for a in (ids[:, :-1], ids[:-1], ids[:-1, :-1], ids[1:, :-1])])
    q = np.concatenate([a.ravel() for a in (ids[:, 1:], ids[1:], ids[1:, 1:], ids[:-1, 1:])])
    edge = ref[q] - ref[p]
    weight = 0.027 + 0.973 * np.minimum(confidence[p], confidence[q]) ** 1.5
    weight *= (stride**2 / np.sum(edge**2, axis=1)) ** 1.5
    e = np.arange(len(edge))
    diff = coo_matrix(
        (np.repeat([-1.0, 1.0], len(e)), (np.r_[e, e], np.r_[p, q])), shape=(len(e), len(ref))
    ).tocsr()
    rhs = diff.T.multiply(weight[None, :]).tocsr()
    mat = (rhs @ diff).tocsc()
    mat[0, 0] += 1.0
    solve = splu(mat, permc_spec="MMD_AT_PLUS_A").solve

    # Complex multiplication is a planar rotation when its modulus is one.
    def local(index):
        v = np.einsum("nij,nj->ni", metric[index], edge)
        return v[:, 0] + 1j * v[:, 1]

    u, v = local(p), local(q)
    rot = np.ones(len(ref), complex)
    errors = []
    for _ in range(iterations):
        goal = (rot[p] * u + rot[q] * v) * 0.5
        uv = solve(rhs @ np.column_stack((goal.real, goal.imag)))
        dd = diff @ uv
        actual = dd[:, 0] + 1j * dd[:, 1]
        corr = np.zeros(len(ref), complex)
        np.add.at(corr, p, weight * actual * np.conj(u))
        np.add.at(corr, q, weight * actual * np.conj(v))
        rot = corr / np.maximum(np.abs(corr), 1e-15)
        errors.append(
            float(np.sqrt(np.average(np.abs(goal - actual) ** 2, weights=weight)) / stride)
        )
    grid = np.indices((h, w), dtype=float)
    delta = (uv - ref).reshape(*rows.shape, 2)
    warp = np.stack(
        [
            map_coordinates(a, grid / stride, order=1, mode="nearest")
            for a in delta.transpose(2, 0, 1)
        ],
        -1,
    )
    return np.moveaxis(grid[::-1], 0, -1) + warp, errors


def _inverse(plan, cells):
    h, w = plan.shape[:2]
    box = np.ceil(plan.max((0, 1))).astype(int)[::-1] + 2
    if np.min(box) < 2 or np.max(box) > 32768 or np.prod(box) > 32_000_000:
        raise ValueError("Projected map is out of bounds. Use a smaller input.")
    uv = np.ascontiguousarray(plan, np.float64)
    ok = np.ascontiguousarray(cells, np.uint8)
    x, y = np.zeros((2, *box), np.float64)
    state = np.zeros(tuple(box), np.uint8)
    fn = _load().sf_inverse
    fn.argtypes = [C.c_int, C.c_int, C.c_void_p, C.c_void_p, C.c_int, C.c_int] + [C.c_void_p] * 3
    fn.restype = C.c_int
    folds = fn(
        h,
        w,
        uv.ctypes.data,
        ok.ctypes.data,
        *map(int, box),
        x.ctypes.data,
        y.ctypes.data,
        state.ctypes.data,
    )
    if folds or (state == 2).any():
        raise ValueError(
            f"Planar map has {folds} inverted or compressed triangles and {int((state == 2).sum())} collisions"
        )
    return np.stack((y, x), axis=-1), state == 1


def _supported(rc, valid, cells):
    """Drop all corners of any full output quad whose preimage spans a cut."""

    def four(a):
        return a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]

    whole = np.logical_and.reduce(four(valid))
    # A rectangle covering these four inverse samples must contain only
    # complete source cells. Checking the rectangle is conservative at corners.
    v = [s[whole] for s in four(rc)]
    lo = np.floor(np.minimum.reduce(v) + 1e-8).astype(int).clip(0, cells.shape)
    hi = np.ceil(np.maximum.reduce(v) - 1e-8).astype(int).clip(0, cells.shape)
    r, c = lo.T
    i, j = hi.T
    holes = np.pad((~cells).astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    crossed = holes[i, j] - holes[r, j] - holes[i, c] + holes[r, c]
    bad = np.zeros_like(whole)
    bad[whole] = (crossed != 0) | (i <= r) | (j <= c)
    retain = valid.copy()
    for part in four(retain):
        part[bad] = False
    complete = np.logical_and.reduce(four(retain))
    keep = np.zeros_like(valid)
    for part in four(keep):
        part |= complete
    return keep, int(bad.sum())


def distortion(grid, valid, step):
    """Singular values of the two triangular surface Jacobians per cell."""
    mask = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a, b, c, d = [
        v[mask].astype(float) for v in (grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:])
    ]
    if not len(a):
        return {"cells": 0}
    p = np.concatenate((b - a, d - c)) / step
    q = np.concatenate((c - a, d - b)) / step
    aa = (p * p).sum(1)
    bb = (q * q).sum(1)
    ab = (p * q).sum(1)
    split = np.hypot(aa - bb, 2 * ab)
    short = np.sqrt(np.maximum(0, (aa + bb - split) * 0.5))
    long = np.sqrt((aa + bb + split) * 0.5)
    error = np.maximum(abs(long - 1), abs(short - 1))
    return {
        "cells": len(a),
        "area_voxels2": float((short * long).sum() * step * step * 0.5),
        "fraction_within_10pct": float((error <= 0.10).mean()),
        "fraction_within_20pct": float((error <= 0.20).mean()),
        "median_largest_error": float(np.median(error)),
        "p95_largest_error": float(np.percentile(error, 95)),
        "min_stretch": float(short.min()),
        "max_stretch": float(long.max()),
    }


@dataclass
class Flat:
    grid: np.ndarray
    valid: np.ndarray
    step: int
    audit: dict

    def save(self, dest, frame):
        return write_grid(dest, frame.native(self.grid), self.valid, self.step)


def flatten(sheet, *, stride=4, iterations=14):
    """Fit an intrinsic parameterization in grid units. Return native RCD coordinates."""
    if not sheet.quads.any() or not (1 <= stride <= 16 and 1 <= iterations <= 100):
        raise ValueError("Expected complete cells, stride 1..16 and 1..100 iterations")
    plan, residual = _plan(sheet, stride, iterations)
    if not np.isfinite(plan).all():
        raise ValueError("Nonfinite planar fit")
    plan -= np.floor(plan.min((0, 1))) - 1
    rc, valid = _inverse(plan, sheet.quads)
    keep, ncut = _supported(rc, valid, sheet.quads)
    # Sample depth only inside the triangle hit by the inverse. Exact edges
    # may have a missing neighbor on one side, so choose a supported owner.
    coords = rc[keep]
    dep = np.full(len(coords), np.nan)
    cells = sheet.quads
    for ry, rx in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
        ij = np.floor(coords + 1.0e-8).astype(int) + (ry, rx)
        ij = ij.clip(0, np.asarray(cells.shape) - 1)
        u, v = (coords - ij).T
        sel = (
            np.isnan(dep)
            & cells[tuple(ij.T)]
            & (np.minimum(u, v) >= -1e-8)
            & (np.maximum(u, v) <= 1 + 1e-8)
        )
        r, c = ij[sel].T
        z = sheet.depth
        a, b, d, e = z[r, c], z[r, c + 1], z[r + 1, c], z[r + 1, c + 1]
        s, t = u[sel].clip(0, 1), v[sel].clip(0, 1)
        dep[sel] = np.where(
            s + t <= 1, a + s * (d - a) + t * (b - a), e + (1 - s) * (b - e) + (1 - t) * (d - e)
        )
    if not np.isfinite(dep).all():
        raise RuntimeError("Inverse escaped measured cells")
    result = np.full((*keep.shape, 3), np.nan, np.float32)
    result[keep, :2] = coords * sheet.step + sheet.start
    result[keep, 2] = dep
    report = distortion(result, keep, sheet.step)
    if not report["cells"]:
        raise ValueError("No complete output cells")
    return Flat(
        result,
        keep,
        sheet.step,
        {
            "input": distortion(sheet.positions(), np.isfinite(sheet.depth), sheet.step),
            "output": report,
            "iterations": iterations,
            "stride": stride,
            "rms": residual,
            "cut_cells": ncut,
            "folds": 0,
            "collisions": 0,
        },
    )
