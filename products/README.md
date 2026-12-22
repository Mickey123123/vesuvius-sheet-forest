# Five selected patches

Each folder contains the measured and flattened versions of a new surface extracted from M7. The public reference named in the folder was used to select the comparison patch after extraction. The coordinates here are Sheet Forest outputs.

| Scroll | Reference | Primary rank | Measured area | Flat area |
| --- | --- | ---: | ---: | ---: |
| 0211 | [Lines](211-lines) | 13 | 154.6 mm² | 152.6 mm² |
| 0306B | [W074](306-w074) | 3 | 170.9 mm² | 165.5 mm² |
| 0841 | [W00](841-w00) | 8 | 88.2 mm² | 82.0 mm² |
| 1447 | [W058](1447-w058) | 27 | 74.4 mm² | 72.4 mm² |
| 1447 | [W060](1447-w060) | 13 | 81.7 mm² | 78.4 mm² |

Select the `*-measured.tifxyz` directory to inspect the original sampled vertices. Its `support.png` is stored alongside it. White identifies retained vertices, gray identifies candidate vertices removed by the second fit. Black includes gaps and areas outside the patch.

Select `*-flat.tifxyz` for the reparameterized grid. The following three images refer only to this grid.

- `center.png` is the rounded mean of the three middle CT samples at offsets −1, 0 and +1.
- `peak.png` is the rounded maximum across seven samples from −3 to +3.
- `valid.png` marks samples with complete nonzero CT input across offsets −12 to +12. A genuine zero also fails this conservative test. A black pixel in the other images is ambiguous without this mask.

For a pixel at column `u` and row `v` use stored-grid column `u / 4` and row `v / 4`. Bilinearly interpolate the four corners to obtain native XYZ, respecting the validity mask. For paired cells the texture occupies four by four pixels. The image omits a duplicated endpoint row and column. The full method is in [flattened.py](../examples/flattened.py).

[All metrics](index.json) · [Background and limits](../docs/RESULTS.md) · [Sources](../NOTICE.md)
