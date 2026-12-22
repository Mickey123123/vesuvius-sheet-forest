"""Conservative sampling and native-coordinate tifxyz export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .core import Forest


@dataclass(frozen=True)
class Frame:
    """Map the final ray dimension of the mask to one native scan axis."""

    start: tuple[int, int, int] = (0, 0, 0)
    axis: str = "y"

    def __post_init__(self):
        if self.axis not in ("x", "y", "z"):
            raise ValueError("Expected x, y or z")
        if len(self.start) != 3 or np.asarray(self.start).dtype.kind not in "iu":
            raise ValueError("Expected three integer ZYX offsets")

    @property
    def axes(self):
        depth = "zyx".index(self.axis)
        return tuple(j for j in range(3) if j != depth) + (depth,)

    def local(self, xyz):
        a = np.asarray(xyz)[..., ::-1] - np.asarray(self.start)
        return a[..., list(self.axes)]

    def native(self, rcd):
        a = np.asarray(rcd)[..., np.argsort(self.axes)] + np.asarray(self.start)
        return a[..., ::-1]


@dataclass
class Sheet:
    depth: np.ndarray
    step: int
    phase: tuple[int, int]
    origin: tuple[int, int]
    key: int
    count: int

    @classmethod
    def from_runs(cls, forest: Forest, records):
        """Trim boundary vertices where a neighbor has no validated link.

        An exported quad can use this vertex in any of four corners. Requiring
        all four edges prevents an implicit bridge across a cut in a chart.
        """
        if not len(records) or np.any(records["group"] != records["group"][0]):
            raise ValueError("Expected one nonempty group")
        good = records["internal"] == 15
        z, x = np.divmod(records["column"], forest.grid_shape[1])
        z0, x0 = int(z.min()), int(x.min())
        a = np.full((z.max() - z0 + 1, x.max() - x0 + 1), np.nan, dtype="f")
        a[z[good] - z0, x[good] - x0] = forest.coordinates(records[good])[:, 2]
        return cls(a, forest.step, forest.phase, (z0, x0), int(records["group"][0]), len(records))

    @property
    def start(self):
        return np.asarray(self.origin) * self.step + np.asarray(self.phase)

    @property
    def quads(self):
        m = np.isfinite(self.depth)
        return m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]

    def positions(self):
        r, c = np.indices(self.depth.shape)
        return np.stack(
            (r * self.step + self.start[0], c * self.step + self.start[1], self.depth), axis=-1
        )

    def area(self, microns):
        """Sum two triangles per supported cell, using its measured diagonal."""
        a = self.depth
        use = self.quads
        p, q, r, s = [x[use].astype("d") for x in (a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:])]

        def twice(peak):
            return self.step * np.sqrt(self.step**2 + (peak - q) ** 2 + (peak - r) ** 2)

        return float((twice(p) + twice(s)).sum() * 0.5 * (microns / 1000.0) ** 2)

    def evaluate(self, rc):
        """Bilinear depth and analytic unit normal on supported cells.

        Out-of-view samples and cells touching a hole have NaN coordinates.
        """
        uv = (np.asarray(rc, dtype="d") - self.start) / self.step
        values = np.full(len(uv), np.nan)
        normals = np.full((len(uv), 3), np.nan)
        mask = ((uv >= 0) & (uv < np.asarray(self.depth.shape) - 1)).all(axis=1)
        if not mask.any():
            return values, normals
        sel = uv[mask]
        i, j = sel.astype(np.intp).T
        u, v = (sel - np.column_stack((i, j))).T
        a = self.depth[i, j]
        b = self.depth[i, j + 1]
        c = self.depth[i + 1, j]
        d = self.depth[i + 1, j + 1]
        values[mask] = (1 - u) * ((1 - v) * a + v * b) + u * ((1 - v) * c + v * d)
        dr = (1 - v) * (c - a) + v * (d - b)
        dc = (1 - u) * (b - a) + u * (d - c)
        n = np.column_stack((-dr, -dc, np.full(len(a), self.step)))
        normals[mask] = n / np.linalg.norm(n, axis=1, keepdims=True)
        return values, normals

    def save(self, dest: Path, frame: Frame):
        """Save scan coordinates in x.tif, y.tif, z.tif and metadata."""
        valid = np.isfinite(self.depth)
        if not self.quads.any():
            raise ValueError("No complete cells on this surface")
        xyz = frame.native(self.positions()).astype("<f4")
        return write_grid(dest, xyz, valid, self.step)


def write_grid(dest, xyz, valid, step):
    """Write a finite native XYZ grid with the conventional (-1,-1,-1) sentinel."""
    dest = Path(dest)
    xyz = np.array(xyz, dtype="<f4", copy=True)
    valid = np.asarray(valid, bool)
    if (
        xyz.shape != (*valid.shape, 3)
        or valid.ndim != 2
        or not valid.any()
        or not np.isfinite(xyz[valid]).all()
        or step <= 0
    ):
        raise ValueError("Invalid surface grid")
    if np.any(xyz[valid] < 0):
        raise ValueError("Valid positions cannot have negative scan coordinates")
    xyz[~valid] = -1
    bounds = [func(xyz[valid], axis=0).tolist() for func in (np.min, np.max)]
    doc = {
        "format": "tifxyz",
        "type": "seg",
        "uuid": dest.name,
        "bbox": bounds,
        "scale": [1 / step, 1 / step],
    }
    dest.mkdir(parents=True, exist_ok=False)
    for k, name in enumerate("xyz"):
        Image.fromarray(xyz[..., k]).save(dest / (name + ".tif"))
    (dest / "meta.json").write_text(json.dumps(doc, indent=2) + "\n")
    return doc
