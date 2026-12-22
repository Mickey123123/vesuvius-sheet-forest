# Sheet Forest

Trace several layers of a rolled papyrus at once. Start with a binary surface prediction, follow thin ridges through the volume, and export the surviving patches as native-coordinate `tifxyz` grids. The tracer runs on a CPU. No GPU, training, manual lines or published meshes are required.

**[Download the offline explorer](https://github.com/Mickey123123/vesuvius-sheet-forest/releases/download/v1.0.0/viewer.html)** · [All 17 cross-sections](docs/GALLERY.md) · [Results and failures](docs/RESULTS.md) · [Reproduce the experiments](docs/REPLAY.md)

![PHerc0306B. The same scan at Z 9600, with 92 measured paper positions shown on the right.](figures/demo.png)

*PHerc0306B at Z 9600. The left image is the scan. Each dot at right marks the center of a foreground run that survived a second trace. The small example below generates this image offline.*

## Why follow several layers?

One connected region in a surface prediction can include dozens of adjacent windings. In a PHerc0306B crop, the largest component contains up to 53 depths on a single ray. A flood fill can go around a crack and come back on another layer.

Sheet Forest starts with the same local connections. It joins stable regions first and refuses any merge that would leave two depths along one ray. It repeats the trace on a displaced grid, checks the results against each other and marks unresolved positions as holes. The optional flattening step makes a second grid with more uniform physical spacing. [How the algorithm works](docs/ALGORITHM.md)

A winding can double back, so it may require multiple patches. Even a very smooth patch can switch layers. Check the original scan before using an export.

## Try the offline example

Open `viewer.html` locally in a browser to explore five comparisons on four scrolls. Select a height and tap near the mint line on either the flattened paper or the original CT to locate the same physical point in the other view. The images and coordinates are embedded. Opening the downloaded file requires no server.

To reconstruct the small PHerc0306B crop, use Python 3.11 or 3.12 and a C++17 compiler on Linux or macOS. Run these commands from the extracted directory. The only network step here is installing the Python packages.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -I VERIFY.py
python -m sheets.build
python -m sheets --demo --minimum 512 --point-xyz 4414 2620 9600 --flatten --out work/demo
python -m examples.check_demo work/demo --out work/section.png
```

Open `work/section.png`. The measured grid at rank 3 has **6,097 complete cells** over 8.63 mm². The check independently verifies all 6,256 foreground midpoints, checks the flattened coordinates against the measured triangles and marks 92 measured positions on the scan. The XYZ argument selects a patch after tracing. It cannot change any connection.

## Use your own prediction

Save a 3D NumPy `.npy` array in **Z, Y, X** order. Accepted types are boolean and uint8. Every nonzero voxel counts as foreground. Threshold probabilities first. Raw grayscale CT intensities are unsuitable as input.

```sh
python -m sheets --mask my_mask.npy --origin-zyx 80 70 60 --axis y \
    --step 4 --minimum 4096 --limit 10 --microns 9.362 --flatten --out work/mine
python -I VERIFY.py work/mine
```

- Set `--origin-zyx` to the native index of the first voxel, and `--microns` to the isotropic scan pitch. Omit the latter if unknown.
- Choose a depth axis perpendicular to the patch. A Y depth axis traces over Z and X. Switch axes at tight turns and inspect each result separately.
- `--minimum` counts sampled runs in a candidate group before filtering. The default `--limit 10` considers the ten largest groups. It does not guarantee ten usable grids.
- Substitute one or more `--point-xyz X Y Z` arguments for `--limit` to locate known positions. The closest eligible grid within three native depth voxels wins. The report records misses.
- Default pairing needs an even step between 2 and 16. Use `--single` to inspect an unpaired fit. Both modes check every native step along each edge.
- Choose a new output directory for each run. See `python -m sheets --help` for details.

## What to open

| File | Meaning |
| --- | --- |
| `index.csv` | One row per selected candidate, including candidates that lose all their cells |
| `report.json` | Input fingerprint, connection counts, support, pair selection, queries and flattening diagnostics |
| `sheet-*/SF-*-measured.tifxyz/` | Original measured vertices in the absolute scan frame |
| `sheet-*/SF-*-flat.tifxyz/` | Optional resampling of the same surface onto a less distorted grid |
| `sheet-*/support.png` | Measured grid. White survives, gray was removed by pairing, black is absent |
| `SHA256SUMS` | Digests of the run's files |

Each `tifxyz` folder holds `x.tif`, `y.tif`, `z.tif` and `meta.json`. All three arrays use −1 for missing vertices. A complete cell needs four valid corners. Grids have scan geometry only. Determine the viewing side and upright direction separately.

## How well does it work?

On a public PHerc0306B comparison, ordering the merges by local stability produced a patch within three depth voxels of 5,398 of 7,810 reference vertices. The same connections in raster order reached 1,421. The additional agreement filter kept 5,183. That comparison selects the best chart using the reference. A separate [single-point test](docs/RESULTS.md#can-one-point-find-a-useful-patch) removes that advantage.

![PHerc0306B. Published, raster, ranked and paired traces at Z 9600 with the surface sampled from the original CT.](figures/306-w074-z9600.jpg)

*On this slice the paired grid follows the reference on all 1,516 comparable rays. At [Z 8832](figures/306-w074-z8832.jpg) it agrees on 248 of 348.*

**The failures are informative.** The selected PHerc0841 patch follows a different layer for part of its length. At PHerc1447 Z 13626, the selected chart misses the reported defect. See [both cases](docs/GALLERY.md), along with CT sampled directly on each output. These are development examples. They establish neither scroll-wide accuracy nor the presence of ink.

![PHerc0841. The ranked trace follows a different winding at Z 14016. Pairing removes this part.](figures/841-w00-z14016.jpg)

The [five example exports](products) include the measured and flattened grids, three-plane center means, a seven-plane maximum and a validity mask. For a full fresh trace of the PHerc0306B example, allow several GB of RAM and install the download dependencies.

```sh
python -m pip install -r requirements-examples.txt
python -m sheets --example 306 --limit 4 --flatten --out work/full
python -m unittest discover -s tests -q
```

[Reproduction guide](docs/REPLAY.md) · [Method](docs/ALGORITHM.md) · [Source data and credit](NOTICE.md)

Code is licensed under [MIT](LICENSE). Scan-derived data, coordinates, measurements and imagery are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
