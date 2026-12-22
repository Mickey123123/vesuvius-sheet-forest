# Reproduce Sheet Forest

The repository includes a real offline example, five selected output pairs, the complete numerical comparison and an offline viewer. The larger reconstruction uses four public crops. It needs no account or GPU.

## 1. Check the release and the small example

Use a fresh directory on Linux or macOS with a C++17 compiler available as `c++`, or set `CXX` to its executable. Python 3.12 is the reference environment. Run all commands from the project root.

```sh
python3 -I VERIFY.py
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m sheets.build
python -m unittest discover -s tests -q
python -m sheets --demo --minimum 512 --point-xyz 4414 2620 9600 --flatten --out work/demo
python -I VERIFY.py work/demo
python -m examples.check_demo work/demo --out work/section.png
```

`VERIFY.py` checks every file listed in the named manifest and ignores extra files such as a local build. Compare the release archive's SHA-256 with the download receipt before extraction. No binary is shipped. Recompile after changing `sheets/trace.cpp`. The loader checks both source and compiled-library fingerprints.

The example uses a 288 × 344 × 384 ZYX subvolume starting at (9456, 2460, 4224) on PHerc0306B and a separate axial image at Z 9600. The tracing code never reads that image. The final check recomputes 6,256 foreground midpoints from the original mask, compares 7,226 flattened points with triangles in the measured grid, then uses the axial image for the [comparison picture](../figures/demo.png). We observed 0.000733 voxel maximum depth error, rounded up. The image had SHA-256 `ff8fe6956e30c1d67306e45649bfb3a12f02d43f28296740e435cfa20a2614e8` on both test systems. Package versions can affect PNG encoding.

The 27 tests also cover exhaustive small contact patterns, overlapping turns of a synthetic helix, thin contacts, clipped runs, deformed surfaces, grid offsets, invalid inputs, preservation of gaps, inverse collisions, numerical registration and rejection of altered data.

## 2. Prepare the public experiment

For the closest match use a clean Linux x86-64 environment, Python 3.12.16 and the versions in [requirements-replay.txt](../requirements-replay.txt). The reference compiler was GCC 11.4.0. Install DejaVu Sans, Sans Bold, Sans Mono and Serif in the OS if you want to reproduce the plate typography. The tracer itself has no font requirement.

The comparison uses four half-open native windows. The following bounds are Z, Y, X, in that order. The windows are chosen examples and do not cover whole scrolls.

| Case | Start, inclusive | Stop, exclusive | Depth | Mask chunks | CT chunks per pass |
| --- | --- | --- | --- | ---: | ---: |
| 211 | 7680, 3072, 2688 | 9216, 3648, 4224 | Y | 192 | 720 |
| 306 | 8448, 2304, 3648 | 9984, 3456, 5184 | Y | 384 | 1,404 |
| 841 | 13632, 2880, 3264 | 15168, 4416, 4416 | X | 384 | 1,690 |
| 1447 | 12864, 3072, 4032 | 14400, 4224, 5568 | Y | 384 | 1,521 |

The initial download is approximately 550 MB of compressed predictions plus 56 MiB of public reference meshes. The two optional CT commands each read 11,188,305,920 bytes of native data plus metadata. Each pass holds one crop in memory and discards it afterwards. Allow ample RAM for the crop, tracing structures and image buffers. A 16 GB machine with few competing processes is a reasonable starting point. Run one case at a time on smaller machines. The offline demo is much smaller.

```sh
python -m pip install -r requirements-replay.txt
python -m sheets.build
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -- 211 306 841 1447
python -m examples.fetch "$@" --cache cache/masks --pins data/masks --workers 4
python -m examples.reference --cache cache/refs
```

For other platforms use `requirements-examples.txt`. Every public URL and input digest is in [the source inventory](../NOTICE.md). No input chunk was absent in the recorded windows. A digest discrepancy stops the run. Do not silently substitute another segmentation or acquisition.

## 3. Rebuild the geometric comparison

The commands below assume a POSIX shell and the environment from step 2. Set `set -- 211 306 841 1447` again if opening another shell. Run once into fresh output directories. The scripts reject existing outputs to avoid mixing experiments.

```sh
python -m examples.compare "$@" --offline --pins data/masks --cache cache --out work/trial
python -m examples.confirm "$@" --results work/trial --cache cache --out work/paired
python -m examples.points "$@" --results work/trial --cache cache --out work/points
python -m examples.axes "$@" --results work/trial --cache cache --out work/axes
python -m examples.check_replay work --only trial paired points axes
```

The first command evaluates every group of at least 4,096 sampled runs and saves the best charts per method. The second keeps the same primary rank and tests pairing, with two more staggered grids as checks. The last experiments query the same completed grids at individual positions. See [the definitions and results](RESULTS.md). None of these commands needs raw CT.

To reproduce the separate command-line export test, run the following loop. These commands exercise the public CLI without loading any reference meshes.

```sh
for spec in 211:16 306:12 841:12 1447:30
do
    key=${spec%:*}
    count=${spec#*:}
    python -m sheets --example "$key" --offline --cache cache/masks \
        --limit "$count" --flatten --out "work/cli/$key"
    python -I VERIFY.py "work/cli/$key"
done
python -m examples.check_replay work --only cli
```

The latter check compares the 30 coordinate files shared by the five published example pairs and the CLI outputs. Directory names differ between experiments, and `uuid` matches the actual directory name in each. For all 70 candidates see the per-case `cli/index.csv` and `cli/report.json` under [evidence](../evidence).

## 4. Rebuild the axial and surface images

The first two commands use the public CT endpoints. The rest are offline. Each height is a quarter, half or three quarters of its case's Z extent. Both PHerc1447 comparisons also include the reported issue at Z 13626.

```sh
python -m examples.scan "$@" --results work/trial --pins data/scan --workers 4 --out work/scans
python -m examples.flattened "$@" --paired work/paired --workers 4 --out work/flat
python -m examples.sections "$@" --results work/trial --cache cache \
    --scans work/scans --paired work/paired --flat work/flat --out work/sections
python -m examples.plates "$@" --sections work/sections --scans work/scans --flat work/flat --out work/plates
python -m examples.viewer 306 211 841 1447 --sections work/sections --scans work/scans \
    --flat work/flat --out work/viewer.html
python -m examples.demo --cache cache/masks --scans work/scans --out work/demo-src
python -m examples.check_replay work
```

The [replay record](../evidence/replay.json) contains 296 comparisons. A second clean Linux run used the pinned prediction and reference cache, fetched the CT again, and reproduced 292 items byte for byte. Four trial reports matched after excluding only their build metadata and timing. The file set includes the coordinate cross-checks, so this is not a count of independent experiments. `check_replay` enforces the same policy. If the check fails on another platform, examine the named files. Floating-point libraries, fonts and codecs can affect byte-level comparisons. No tolerance is silently added.

`viewer.html` contains all imagery, line segments and coefficients needed for the two-way point lookup. A compact version can be made with `--compact` and a new filename. The interactive images are compressed previews. Use the lossless files in [products](../products) for pixel-level work.

## 5. Optional official-reader check

Install the Vesuvius Challenge [vc_reader at revision 728f25b](https://github.com/ScrollPrize/villa/tree/728f25be9a086c530cfaed82836b3da0036dc1db/vc_reader) following its build instructions. Make its Python module importable in this environment.

```sh
python -m examples.check_villa products --out work/five-pairs.json
python -m examples.check_villa work/cli --out work/villa.json
```

The first call checks ten bundled grids. The second call exercises the full set of 137 exports and corresponds to [the interoperability record](../evidence/villa.json). The script checks valid masks, all XYZ values, stored shapes, scale and identity, then compares `points_at` in linear mode on every complete cell with the mean of its four corners. This check is separate from measuring correspondence to the intended paper layer.
