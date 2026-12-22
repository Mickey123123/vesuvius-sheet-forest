import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from sheets.__main__ import main
from sheets.flatten import _inverse, flatten
from sheets.surface import Frame, Sheet, write_grid


def read(sheet):
    coords = []
    for axis in "xyz":
        with Image.open(sheet / (axis + ".tif")) as src:
            coords.append(np.asarray(src).copy())
    return np.stack(coords, -1)


class FlatTests(unittest.TestCase):
    def test_oblique_metric_and_missing_region(self):
        _, x = np.mgrid[:60, :80]
        for slope in (0.0, 0.5, 1.3, -1.45):
            depth = (655 + slope * x * 4).astype("f")
            depth[25:36, 30:36] = np.nan
            sheet = Sheet(depth, 4, (0, 0), (0, 0), 0, depth.size)
            flat = flatten(sheet)
            self.assertEqual(flat.audit["output"]["fraction_within_10pct"], 1)
            self.assertGreater(flat.audit["output"]["area_voxels2"], 0.94 * sheet.area(1000))
            r, c, z = flat.grid[flat.valid].T
            np.testing.assert_allclose(z, c * slope + 655, atol=0.0002, rtol=0.0)
            self.assertFalse(((r > 96.01) & (r < 143.99) & (c > 116.01) & (c < 143.99)).any())

    def test_fold_rejected(self):
        i, j = np.mgrid[:20, :30]
        plan = np.stack((31 - j, 1 + i), -1)
        with self.assertRaisesRegex(ValueError, "inverted"):
            _inverse(plan, np.ones((19, 29), bool))

    def test_two_patches_at_same_UV_rejected(self):
        y, x = np.mgrid[:14, :24]
        plan = np.stack((1 + x % 12, 1 + y), -1)
        cells = np.ones((13, 23), bool)
        cells[:, 11] = False
        with self.assertRaisesRegex(ValueError, "collisions"):
            _inverse(plan, cells)

    def test_invalid_export(self):
        sheet = Sheet(np.ones((4, 4), "f") * np.nan, 4, (0, 0), (0, 0), 0, 0)
        with self.assertRaises(ValueError):
            flatten(sheet)
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "bad"
            with self.assertRaises(ValueError):
                sheet.save(folder, Frame())
            with self.assertRaises(ValueError):
                write_grid(folder, np.full((1, 1, 3), -1), np.ones((1, 1), bool), 4)
            self.assertFalse(folder.exists())

    def test_no_bridge_over_diagonal_gap(self):
        y, x = np.mgrid[:96, :112]
        d = (20 + 0.6 * x + 0.2 * y).astype("f")
        d[(x == y) | (x == y + 1)] = np.nan
        f = flatten(Sheet(d, 4, (0, 0), (0, 0), 22, d.size))
        row, col = f.grid[..., 0], f.grid[..., 1]
        a = col > row
        self.assertTrue(a[f.valid].any() and not a[f.valid].all())
        for axis in (0, 1):
            paired = np.take(f.valid, np.arange(a.shape[axis] - 1), axis) & np.take(
                f.valid, np.arange(1, a.shape[axis]), axis
            )
            self.assertFalse((np.diff(a, axis=axis) & paired).any())


class CliTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.out = self.root / "exports"
        self.path = self.root / "source.npy"

    def run_cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main([*args, "--out", str(self.out)])

    def verify(self):
        files = set()
        for row in (self.out / "SHA256SUMS").read_text().splitlines():
            expected, key = row.split("  ", 1)
            files.add(key)
            self.assertEqual(expected, hashlib.sha256((self.out / key).read_bytes()).hexdigest())
        self.assertEqual(
            files | {"SHA256SUMS"},
            {p.relative_to(self.out).as_posix() for p in self.out.rglob("*") if p.is_file()},
        )

    def test_zyx_xyz_and_sha(self):
        raw = np.zeros((80, 45, 104), np.uint8)
        raw[:, 12:16, :] = 255
        raw[:, 22:26, :] = 1
        np.save(self.path, raw)
        report = self.run_cli(
            "--mask",
            str(self.path),
            "--origin-zyx",
            "80",
            "70",
            "60",
            "--step",
            "2",
            "--minimum",
            "20",
            "--microns",
            "9",
            "--point-xyz",
            "90",
            "93.5",
            "95",
            "--point-xyz",
            "90",
            "93.6",
            "95",
            "--point-xyz",
            "90",
            "76",
            "95",
            "--flatten",
        )
        self.assertEqual(len(report["sheets"]), 1)
        self.assertEqual([x["rank"] for x in report["queries"]], [1, 1, None])
        for title in ("measured", "flat"):
            path = self.out / "sheet-0001" / report["sheets"][0][title + "_grid"]
            a = read(path)
            use = (a >= 0).all(-1)
            self.assertTrue(use.any())
            np.testing.assert_array_equal(a[~use], -1)
            self.assertTrue((abs(a[use][:, 1] - 93.5) < 0.0001).all())
            self.assertTrue((a[use][:, 0] >= 60).all() and (a[use][:, 2] >= 80).all())
            meta = json.loads((path / "meta.json").read_text())
            self.assertEqual(meta["scale"], [0.5, 0.5])
            self.assertEqual(meta["bbox"], [a[use].min(0).tolist(), a[use].max(0).tolist()])
        self.verify()
        with self.assertRaises(SystemExit):
            self.run_cli("--demo")
        self.verify()

    def test_odd_step_single_axis(self):
        a = np.zeros((45, 51, 60), bool)
        a[17:19] = True
        np.save(self.path, a)
        r = self.run_cli(
            "--mask", str(self.path), "--step", "3", "--axis", "z", "--minimum", "12", "--single"
        )
        self.assertEqual(len(r["sheets"]), 1)
        grid = read(self.out / "sheet-0000" / r["sheets"][0]["measured_grid"])
        self.assertTrue((grid[..., 2][grid[..., 2] >= 0] == 17.5).all())
        self.assertIsNone(r["sheets"][0]["area_mm2"])
        self.verify()

    def test_pin_miss(self):
        a = np.zeros((35, 36, 37), bool)
        a[:, :, 6:9] = True
        np.save(self.path, a)
        r = self.run_cli(
            "--mask",
            str(self.path),
            "--axis",
            "x",
            "--point-xyz",
            "13",
            "18",
            "19",
            "--minimum",
            "10",
        )
        self.assertEqual(r["sheets"], [])
        self.assertEqual(r["queries"][0]["rank"], None)
        self.verify()

    def test_invalid_parameters_leave_no_output(self):
        np.save(self.path, np.ones((1, 2, 3), "f"))
        for args in (
            ["--mask", str(self.path), "--axis", "j"],
            ["--demo", "--step", "3"],
            ["--demo", "--microns", "8"],
            ["--demo", "--minimum", "0"],
            ["--demo", "--point-xyz", "nan", "2", "3"],
            ["--mask", str(self.path), "--origin-zyx", "0", "0", "-1"],
        ):
            with self.assertRaises(SystemExit):
                self.run_cli(*args)
        with self.assertRaises(ValueError):
            self.run_cli("--mask", str(self.path))
        self.assertFalse(self.out.exists())

    def test_real_offline_export(self):
        r = self.run_cli(
            "--demo", "--minimum", "512", "--point-xyz", "4414", "2620", "9600", "--flatten"
        )
        self.assertEqual(r["queries"][0]["rank"], 3)
        self.assertEqual(r["sheets"][0]["cells"], 6097)
        self.assertAlmostEqual(r["sheets"][0]["area_mm2"], 8.625196547, places=6)
        self.assertTrue("output" in r["sheets"][0]["flatten"])
        self.verify()


if __name__ == "__main__":
    unittest.main()
