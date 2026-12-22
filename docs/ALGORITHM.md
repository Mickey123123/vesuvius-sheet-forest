# Following a layer through a stack

A papyrus sheet can fold back on itself. This method represents a small piece by one depth per ray. It can split a fold into several charts, and it can lose a narrow connection between them. The benefit is a simple, testable constraint. No two foreground runs in one group can share a ray. That property alone does not establish physical identity.

## Coordinates

The CLI reads `mask[z,y,x]` in scan coordinates. A [Frame](../sheets/surface.py) reorders the axes internally.

| Depth axis | Internal row, column, depth | Example |
| --- | --- | --- |
| Y | Z, X, Y | PHerc0306B |
| X | Z, Y, X | PHerc0841 |
| Z | Y, X, Z | Transverse surfaces |

Indices denote voxel centers. A native voxel has integer coordinates. The center of an even-width run lies half a voxel between them. Depth comparisons in this repository are axial distances in native voxels. They are sensitive to slope and should not be read as nearest-surface distances.

A chart can be sparse. Its grid indices are relative to the smallest row and column of its own group. Convert a grid vertex to its local ray by adding `first_ray` to `step × (row, column)`. For a resampled flat grid, always read its XYZ files. There is no single affine map back to the scan.

## 1. Follow contacts in both directions

[trace.cpp](../sheets/trace.cpp) enumerates maximal nonzero runs with widths 1–10 along each sampled ray. A run touching a depth boundary is excluded. It stores the sum of the inclusive endpoints as twice the midpoint.

To reach the next sampled ray, the tracer walks every intervening native ray along the row or column. Each step must have one overlapping foreground run, and the same test backwards must recover the starting run. It rejects clipped runs and jumps over three depth voxels in a single step. The total endpoint displacement may not exceed 2.5 depth voxels per native step. A gap at an unsampled intermediate position can therefore invalidate a stride-four edge.

The Python API can also take an integer lower depth origin for each input column. That offset participates in all overlap, distance and pairing calculations. No scan-specific origin model is required for the CLI.

## 2. Order joins by surrounding evidence

Check every square incident on a node. The two routes to the opposite corner must end at the same run. Missing links and failures start a breadth-first distance calculation along eligible edges. It measures distance to a failure in graph steps, capped at 255. This is a ranking signal. It is not a probability.

The primary sort key for an edge is the smaller of its two endpoint distances, largest first. The secondary key penalizes changes in width and direction, motion in depth and weak overlap. Let `R` be the sum of absolute width changes plus changes in successive signed twice-midpoint steps, `D` the absolute total twice-midpoint displacement and `O` the smallest integer overlap along the edge.

| Trace | Local penalty, smaller first | Tie order |
| --- | --- | --- |
| Ranked | `min(120, 2R + D + 4 max(0, 4−O))` | Input order |
| Perturbed | `min(120, R + 3D + 6 max(0, 5−O))` | Reverse input order |
| Raster | Ignores distance and penalty | Input order |

Input order visits each ray in row-major order, then runs in increasing depth, then the positive column and positive row links. A separate unconstrained union records baseline components for diagnostics. It has no influence on the ordering.

## 3. Enforce one depth per ray

Each disjoint set starts with one foreground run. For each eligible edge in order, keep the current sets if they already share a root. Otherwise check their ray sets for intersection. Merge only two disjoint ray sets. The result is a forest of accepted joins. This is a greedy construction. A late contradiction can block a merge but cannot undo a poor early choice.

The implementation joins by size and scans small sets with a stamped scratch array. Larger sets use a hash index over occupied rays. The record array distinguishes a locally eligible link from one whose endpoints finished in the same constrained group. It records both raw component and final group.

Group ranks start at zero and decrease in size, with root ID as the tie break. Ranks can change with crop, axis, spacing or sampling phase. A vertex can enter the measured candidate only when it has four internal links. A supported cell needs four valid vertices. Boundary erosion avoids treating two nearby runs separated by a cut as the endpoints of a valid interpolation edge.

## 4. Check a displaced grid

The default step is four. The primary trace uses offset (0,0). A second trace shifts both axes by half a step, uses the perturbed penalty and reverses ties. Each primary cell center now coincides with one of its rays.

[Pairing](../sheets/pair.py) compares the bilinear center and analytic normal of a primary quad with candidate midpoints and central-difference normals on the second grid. Candidates must be within three depth voxels and have a normal dot product of at least 0.90. A center votes only when exactly one candidate qualifies. Each chart elects the partner with the most votes, with smaller rank breaking ties. Votes are counted on the same set of primary centers in both directions.

A retained vertex requires reciprocal selection and four surrounding centers that all vote for the selected partner. Its depth is the original primary midpoint. A second fit can remove vertices, but cannot move them or invent missing coordinates. Two fits use the same binary prediction, so they can agree on the wrong layer.

## 5. Flatten the measured patch

[flatten.py](../sheets/flatten.py) estimates the metric of the depth graph in grid units. For a depth gradient `g`, local squared lengths follow `I + g gᵀ`. The solver smooths the gradient products over measured quads with both absolute slopes at most 2.5. It takes the positive square root of that metric and samples a coarser control lattice every four source-grid steps.

The planar fit alternates 14 times between local rotations and a sparse least-squares solve for planar vertex positions. An anchor removes translation. A weak regularizer crosses local holes to stabilize the coordinate system. It cannot supply any missing XYZ sample. The fitted displacement is interpolated back to the source vertices.

Only complete source cells are rasterized. The two triangles share the top-right to bottom-left diagonal. A compressed or inverted triangle, or a conflicting inverse at a sampled output location, rejects the flat export. Collisions between unsampled points are not ruled out. For each otherwise complete output quad the program checks the rectangle covering the four inverse positions for missing source cells. A test failure removes all four corners. Isolated vertices are dropped.

The final audit reports the smaller and larger singular values of each triangular surface Jacobian. A triangle counts as within 10% when both lie in [0.9,1.1]. The percentage weights each triangle equally. Surface areas sum 3D triangle areas. Gaps, boundary losses and discarded slivers can reduce the measured area after resampling. No blanket distortion or sheet-identity certificate is implied.

## Inspect a run in Python

```python
import numpy as np
from sheets.core import trace
from sheets.pair import corroborate

with np.load("data/demo/mask.npz", allow_pickle=False) as data:
    mask = np.ascontiguousarray(data["zyx"].transpose(0, 2, 1))

a = trace(mask, step=4)
b = trace(mask, step=4, phase=(2, 2), order="perturbed")
for sheet, match in corroborate(a, b, minimum=512):
    paired = match.restrict(sheet)
    print(match.first, match.second, match.mutual, paired.quads.sum())
```

An intact measured patch is the right place to begin scan-level inspection. Use the [gallery](GALLERY.md) to compare a successful local trace, an incomplete fold and a switch to an adjacent winding.
