# Results on four public windows

The practical question is whether a candidate follows the intended piece of papyrus. We used the released binary M7 surface predictions to build every grid. Published segment meshes provide comparisons after tracing. Native CT gives a second way to inspect the outcome. A published mesh may have errors or include more than one crossing of the same ray.

These are selected development cases, including a known hard winding. They were used while developing the method. The single-point and second-axis experiments followed inspection of the first comparison. Counts on neighboring rays and repeated queries are correlated. No reading, ink label or model confidence entered the tracer.

[All 17 axial comparisons](GALLERY.md) · [Rebuild the measurements](REPLAY.md) · [Exported grids](../products)

## Does the connection order matter?

The baseline and the ranked forest use the same local edges, the same step of four native voxels and the same one-depth constraint. Raster order accepts eligible edges in storage order. Ranked order starts with the edges furthest from a local failure and uses motion, overlap and bending to break ties. The paired output requires agreement with a second trace displaced by two voxels in both axes.

| Scroll | Max depths on one ray in the largest unconstrained component | Conflicting edges, raster | Conflicting edges, ranked | Ranked groups ≥4,096 runs | Nonempty paired outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0211 | 32 | 89,026 | 15,402 | 82 | 78 |
| 0306B | 53 | 281,319 | 49,806 | 130 | 123 |
| 0841 | 56 | 339,878 | 76,568 | 197 | 171 |
| 1447 | 61 | 198,827 | 41,660 | 217 | 202 |

The 574 nonempty outputs are local patches across many depths. They can overlap in projection and can be fragments of the same winding. Fewer rejected edges show that the ordering gives a more internally consistent partition. A consistent partition can still follow the wrong layer.

## How closely does a patch follow a public surface?

For each in-bounds reference vertex with positive coordinates, evaluate a candidate at the same two projected coordinates. This requires four finite corners. **Near** means a depth difference of at most three native voxels. **Far** means at least eight. Missing coverage and intermediate differences count in neither column. The denominator includes every in-bounds reference vertex.

For each reference, choose the chart with the largest near count and break ties by the count within one voxel, then lower rank. Give raster order the same advantage. Retain the winning primary rank after pairing even if another post-filter chart would score higher. This is a deliberately optimistic search over completed outputs.

| Reference | Vertices | Raster near / far | Ranked near / far | Paired near / far | Paired rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0211 lines](../evidence/211/audit.json) | 8,747 | 3,575 / 3,903 | 3,575 / 3,904 | 3,514 / 3,849 | 13 |
| [0306B W074](../evidence/306/audit.json) | 7,810 | 1,421 / 1,914 | 5,398 / 765 | 5,183 / 650 | 3 |
| [0841 W00](../evidence/841/audit.json) | 8,897 | 489 / 447 | 1,202 / 2,878 | 1,024 / 1,106 | 8 |
| [1447 W058](../evidence/1447/audit.json) | 162,140 | 8,990 / 411 | 22,613 / 20,075 | 21,755 / 18,548 | 27 |
| [1447 W060](../evidence/1447/audit.json) | 170,388 | 43,538 / 2,838 | 46,955 / 5,636 | 44,777 / 4,041 | 13 |

**PHerc0306B is the clearest improvement.** At [Z 9600](../figures/306-w074-z9600.jpg), the paired trace agrees with a reference crossing on all 1,516 comparable lateral stations. Raster order agrees at 188 of 564. At [Z 8832](../figures/306-w074-z8832.jpg) the same paired trace agrees at 248 of 348 and differs by at least eight voxels at 64. One favorable section does not certify the full patch.

**PHerc0211 doubles back.** The in-bounds reference contains two connected pieces of 4,421 and 4,326 vertices. All 3,575 close ranked points belong to the first piece. Only ten of its vertices differ by at least eight voxels. A different winding under much the same projected area accounts for most large differences in the combined result. [Per-component record](../evidence/211/lines/section.json)

**PHerc0841 exposes a layer choice.** At [Z 14016](../figures/841-w00-z14016.jpg) the ranked trace differs by at least eight voxels on all 820 comparable rays. Pairing removes this section. Two additional sampling offsets test how conservative that removal was. With offset (3,3), all 45,259 comparable retained cell centers agree in depth and normal, while 22,910 of 29,371 comparable removed centers differ by at least eight voxels. Offset (1,1) still disagrees by at least eight on 1,411 of 41,505 comparable retained centers. For the other four selected patches neither additional offset produces a far difference on commonly observed retained centers. These offsets share a source prediction.

**PHerc1447 remains difficult.** More reference matches come with more large discrepancies. At [Z 13626 on W058](../figures/1447-w058-z13626.jpg), the selected paired output is far on all 128 comparable stations. The known problem at [X 4656, Y 3713](https://github.com/ScrollPrize/villa/issues/3076) remains unresolved. The local reference itself crosses low-density space. Using a different depth here would require additional evidence.

## Can one point find a useful patch?

The [69-query evaluation](../evidence/points/all.csv) selects just one candidate per XYZ location. For each connected reference component of at least 100 in-bounds vertices, divide its projected bounding rectangle into three rows and four columns. In each bin of at least 32 vertices use the vertex closest to the bin center. Choose the grid with smallest absolute depth error within three voxels of this anchor. No eligible grid means a miss. Test on vertices of the same component more than 96 native voxels away in 3D. A missed query contributes the full eligible denominator and zero near or far samples.

| Reference | Queries | Successful anchors, raster / ranked / paired | Near fraction over all distant vertices, raster / ranked / paired | Paired far fraction |
| --- | ---: | ---: | ---: | ---: |
| 0211 lines | 23 | 11 / 11 / 11 | 34.09% / 34.51% / 33.93% | 0.37% |
| 0306B W074 | 12 | 3 / 9 / 9 | 4.03% / 51.85% / 49.78% | 6.18% |
| 0841 W00 | 12 | 7 / 7 / 3 | 1.05% / 5.17% / 2.80% | 3.12% |
| 1447 W058 | 11 | 1 / 2 / 2 | 0.25% / 2.45% / 2.35% | 2.09% |
| 1447 W060 | 11 | 0 / 0 / 0 | 0% / 0% / 0% | 0% |

Here the same distant vertex can be evaluated from several different anchors. For PHerc0841, 24.10% of the ranked comparisons are far, dropping to 3.12% after pairing at the cost of four anchor hits. For PHerc1447 W060 a strong best-chart comparison coexists with eleven misses. The single-point method often finds no usable local support at a specified position.

A [supplementary search](../evidence/axes/reference.csv) also tests the perpendicular projection. At the original three-voxel threshold, allowing either axis reduces paired PHerc0306B near coverage to 38.29% and raises the far fraction to 13.21%. PHerc0841 finds five anchors but the far fraction rises to 7.75%. W058 finds three anchors and W060 still finds none. The complete results include thresholds of one, three, five, seven and nine voxels.

## Does flattening preserve shape?

The table uses all supported cells. For each of their two triangles we measure the smaller and larger singular values of the 3D coordinate Jacobian divided by the nominal step. Both must be between 0.90 and 1.10 to count. The right column is recomputed from serialized float32 coordinates.

| Reference | Measured area, mm² | Flattened area, mm² | Triangles within 10% before | After |
| --- | ---: | ---: | ---: | ---: |
| 0211 lines | 154.605 | 152.632 | 42.73% | 98.32% |
| 0306B W074 | 170.932 | 165.470 | 10.48% | 95.71% |
| 0841 W00 | 88.215 | 81.950 | 6.67% | 89.45% |
| 1447 W058 | 74.405 | 72.411 | 9.89% | 95.06% |
| 1447 W060 | 81.714 | 78.355 | 17.91% | 97.32% |

Area decreases partly because cells next to holes and cuts are removed. Compare the validity maps in [products](../products) before interpreting a gap. A highly regular surface can still be on a neighboring winding.

## Can other software read the exports?

We exercised the CLI on the largest 16, 12, 12 and 30 groups in the four windows. Of 70 candidates, one PHerc1447 group lost all paired cells. Another retained its measured grid but the flattening check rejected six compressed or inverted triangles. The [official reader check](../evidence/villa.json) opened the resulting 69 measured and 68 flat exports. It checked 12,092,395 vertices and bilinear midpoints of 11,766,380 complete cells. The largest absolute coordinate error was 0.000855 voxel, rounded up. This is a serialization and interpolation test.

The [replay guide](REPLAY.md) explains how to rerun these comparisons. None of the CT or mesh measurements establishes a transcription.
