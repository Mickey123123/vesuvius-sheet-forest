# Sources, changes and terms

## Code

The Python, C++ and HTML source in this project is available under the [MIT license](LICENSE). External dependencies remain under their own licenses. Sheet Forest is an independent project. The upstream authors and Vesuvius Challenge have not certified these results.

## Scan-derived data

Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. [Vesuvius Challenge — CT Scans of Herculaneum Papyri](https://scrollprize.org/data). Vesuvius Challenge.

The scan-derived data, geometries, images, embedded viewer data, measurements and tables are distributed under [Creative Commons Attribution-NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). Credit the data providers and the relevant surface authors, acknowledge modifications, link the license and observe the noncommercial conditions. The [data page](https://scrollprize.org/data) gives the provider's citation instructions.

| Source catalog | CT volume | Voxel pitch | Published comparison |
| --- | --- | ---: | --- |
| [PHerc0211](https://scrollprize.org/data_browser/PHerc0211) | 20250821151803 | 9.362 µm | Vesuvius Challenge segment [20261028201525-crop1711-lines123-v9](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0211/segments/20261028201525-crop1711-lines123-v9/mesh/20261028201525-on-20250821151803-9.362um.tifxyz/meta.json) |
| [PHerc0306B](https://scrollprize.org/data_browser/PHerc0306B) | 20250521133212 | 8.640 µm | [SirProdigle, PHerc0306B First Letters](https://github.com/SirProdigle/pherc0306b-first-letters/tree/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3), W074. [Data license](https://github.com/SirProdigle/pherc0306b-first-letters/blob/7e40c10c231b8ebe4c9ce6dbc92e4f931bee1ab3/LICENSE-DATA) |
| [PHerc0841](https://scrollprize.org/data_browser/PHerc0841) | 20250821151531 | 9.366 µm | Vesuvius Challenge segment [20260220213127-w00](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/meta.json) |
| [PHerc1447](https://scrollprize.org/data_browser/PHerc1447) | 20250521151220 | 8.640 µm | [YoussefMoNader, ink-8um-pherc1447-surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317), W058 and W060 |

The Vesuvius Challenge hosts the level-zero masked CT volumes and the binary M7 surface predictions dated 20260413222639 at threshold 0.2. [Scan receipts](data/scan) and [mask receipts](data/masks) identify the exact public endpoints, metadata digests and every requested chunk. [Reference pins](examples/reference.py) list the URLs and SHA-256 values of the 15 published XYZ files. The [case definitions](examples/cases.py) give all window bounds. W058 includes an inspection point from [Villa issue 3076](https://github.com/ScrollPrize/villa/issues/3076).

Changes include crop selection, binary conversion for the small demo, extraction and ranking of new patches, triangulation, metric flattening, resampling CT at measured locations, color overlays and encoded previews. The five example grids were generated from the released M7 masks. The reference meshes were used for selection and comparison. Plots and the viewer include intersections with those references. The full source scans, reference volumes, trained models, ink predictions and transcriptions are not bundled.

The [official Villa reader](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/vc_reader) is an optional interoperability check. This repository does not package its binaries. The static comparison images use DejaVu fonts when installed. No font files are included.
