"""Synthetic truth is constructed without using the implementation under test."""

import unittest

import numpy as np

from sheets.core import trace
from sheets.locate import locate
from sheets.pair import corroborate
from sheets.surface import Frame, Sheet


def twin():
    raw = np.zeros((61, 73, 45), "u1")
    raw[:, :, 6:9] = 1
    raw[:, :, 26:30] = 251
    return raw


class GraphTests(unittest.TestCase):
    def test_limit_and_empty(self):
        f = trace(np.zeros((14, 17, 5), bool))
        self.assertEqual(len(f.records), 0)
        self.assertEqual(len(f.order(1)), 0)
        self.assertEqual(f.stats["groups"], 0)
        self.assertEqual(list(f.groups(1)), [])
        f = trace(twin())
        self.assertEqual(len(list(f.groups(1, 1))), 1)
        self.assertEqual(list(f.groups(1, 0)), [])

    def test_exact_two_planes(self):
        for method in ("ranked", "perturbed", "raster"):
            f = trace(twin(), order=method)
            self.assertEqual(f.grid_shape, (16, 19))
            self.assertEqual(f.stats["groups"], 2)
            self.assertEqual(f.stats["conflicts"], 0)
            for block, z in zip(f.groups(10), (7.0, 27.5)):
                self.assertEqual(len(block), 304)
                self.assertTrue(np.all(f.coordinates(block)[:, 2] == z))
                self.assertTrue(np.all(block["internal"] == block["eligible"]))
                self.assertEqual(int((block["internal"] == 15).sum()), 14 * 17)

    def test_no_truncated_or_thick_runs(self):
        data = np.zeros((8, 9, 38), np.uint8)
        data[:, :, :3] = 1
        data[:, :, 6:16] = 1
        data[:, :, 18:29] = 1
        data[:, :, 35:] = 1
        f = trace(data, step=1)
        self.assertEqual(len(f.records), 72)
        self.assertTrue((f.records["width"] == 10).all())
        self.assertTrue((f.records["midpoint"] == 21).all())

    def test_real_intermediate_gap(self):
        data = twin()
        data[:, 11, :] = 0
        f = trace(data, step=4)
        self.assertEqual(f.stats["groups"], 4)
        for group in f.groups(1):
            x = f.coordinates(group)[:, 1]
            self.assertTrue(x.max() < 11 or x.min() > 11)

    def test_split_contact_is_blocked(self):
        data = np.zeros((11, 13, 16), bool)
        data[:, :6, 4:11] = True
        data[:, 6:, 4:6] = True
        data[:, 6:, 8:11] = True
        f = trace(data, step=1)
        self.assertEqual(len(f.order(1)), 3)
        f = trace(data[:, ::-1, :], step=1)
        self.assertEqual(len(f.order(1)), 3)

    def test_varying_column_origin(self):
        data = np.zeros((27, 31, 53), "u1")
        origins = np.arange(31) + 56
        for x, start in enumerate(origins):
            data[:, x, 97 - start : 101 - start] = 1
        f = trace(data, step=3, origins=origins)
        self.assertEqual(f.stats["groups"], 1)
        self.assertTrue((f.coordinates(f.records)[:, 2] == 98.5).all())

    def test_no_duplicate_depth_on_spiral(self):
        y, x = np.mgrid[-35:36, -35:36]
        take = (np.hypot(y, x) > 7) & (np.hypot(y, x) < 32)
        h = 6 + np.rint((np.arctan2(y, x) + np.pi) * 16 / (2 * np.pi)).astype(int)
        d = np.arange(66)
        a = np.zeros((*h.shape, 66), bool)
        for shift in range(0, 40, 16):
            a |= take[..., None] & (abs(d - h[..., None] - shift) <= 1)
        for method in ("ranked", "raster", "perturbed"):
            f = trace(a, step=1, order=method)
            largest = f.order(1, "component")[0]
            rays = f.records["column"][f.records["component"] == largest]
            self.assertGreaterEqual(int(np.bincount(rays).max()), 3)
            self.assertGreater(f.stats["conflicts"], 0)
            count = 0
            for records in f.groups(1):
                self.assertEqual(len(records), len(np.unique(records["column"])))
                count += len(records)
            self.assertEqual(count, len(f.records))

    def test_single_depth_and_accounting_on_random_inputs(self):
        rng = np.random.default_rng(413)
        for i in range(14):
            a = (rng.random((17 + i, 23, 29)) < (0.10 + 0.045 * i)).astype("u1")
            origins = rng.integers(-2, 3, size=23)
            f = trace(a, step=1 + i % 4, origins=origins)
            f2 = trace(a.copy(), step=1 + i % 4, origins=origins)
            np.testing.assert_array_equal(f.records, f2.records)
            s = f.stats
            self.assertEqual(
                s["horizontal"] + s["vertical"], s["redundant"] + s["joined"] + s["conflicts"]
            )
            self.assertEqual(len(f.order(1)), s["groups"])
            self.assertTrue(
                (f.records["eligible"] == (f.records["internal"] | f.records["exceptional"])).all()
            )
            self.assertFalse((f.records["internal"] & f.records["exceptional"]).any())
            self.assertEqual(sum(map(len, f.groups(1))), len(f.records))

    def test_each_possible_one_step_link(self):
        # Exhaust all 2^6 × 2^6 binary ray pairs. The two boundary samples are air.
        numbers = np.arange(64)[:, None]
        rows = (numbers >> np.arange(6)) & 1
        all_pairs = np.array(np.meshgrid(np.arange(64), np.arange(64))).reshape(2, -1).T
        a = np.pad(rows[all_pairs], ((0, 0), (0, 0), (1, 1))).astype("u1")
        f = trace(a, step=1)

        def intervals(x):
            edges = np.flatnonzero(np.diff(x))
            return [(left + 1, right) for left, right in edges.reshape(-1, 2)]

        def links(u, v):
            return [q for q in v if max(u[0], q[0]) <= min(u[1], q[1])]

        expected = []
        for i, block in enumerate(a):
            p, q = map(intervals, block)
            for source in p:
                target = links(source, q)
                valid = (
                    len(target) == 1
                    and len(links(target[0], p)) == 1
                    and abs(sum(source) - sum(target[0])) <= 5
                )
                if valid:
                    expected.append((i, sum(source)))
        actual = f.records[(f.records["eligible"] & 1) > 0]
        np.testing.assert_array_equal(
            np.array(expected), np.column_stack((actual["column"] // 2, actual["midpoint"]))
        )

    def test_reject_invalid(self):
        a = twin()
        for kwargs in (
            {"step": 0},
            {"step": 17},
            {"phase": (4, 0)},
            {"phase": (0, 0, 0)},
            {"origins": [0] * 72},
            {"origins": np.ones(73)},
            {"order": "greedy"},
        ):
            with self.assertRaises(ValueError):
                trace(a, **kwargs)
        for b in (a.astype("f"), a[0], a[:0], a[:, :, :2]):
            with self.assertRaises(ValueError):
                trace(b)


class SurfaceTests(unittest.TestCase):
    def test_reference_frame(self):
        a = np.array([[101, 202, 303], [109, 214, 320]], dtype=float)
        for axis in "xyz":
            f = Frame((300, 200, 100), axis)
            q = f.local(a)
            np.testing.assert_array_equal(f.native(q), a)
            np.testing.assert_array_equal(
                q[:, 2], a[:, "xyz".index(axis)] - "xyz".index(axis) * 100 - 100
            )

    def test_area_and_normal(self):
        a = twin()
        f = trace(a)
        s = Sheet.from_runs(f, next(f.groups(5)))
        self.assertEqual(s.area(1000), 13 * 16 * 16)
        d, n = s.evaluate([[9.1, 10.5], [1, 1], [-1, 4], [12, 72]])
        self.assertEqual(d[0], 7)
        np.testing.assert_array_equal(n[0], [0, 0, 1])
        self.assertTrue(np.isnan(d[1:]).all())

    def test_pairs_and_lookup(self):
        a = twin()
        f = trace(a)
        s = trace(a, phase=(2, 2), order="perturbed")
        candidates = []
        for sheet, pair in corroborate(f, s, 1):
            self.assertTrue(pair.mutual)
            self.assertGreater(pair.shared, 100)
            core = pair.restrict(sheet)
            self.assertLess(core.quads.sum(), sheet.quads.sum())
            candidates.append((pair.first, core))
        idx, d = locate(candidates, [[14, 20, 7.1], [12, 44, 28], [22, 22, 18]])
        np.testing.assert_array_equal(idx, [0, 1, -1])
        np.testing.assert_allclose(d, [0.1, 0.5, np.inf])

    def test_mismatch_and_absence(self):
        a = twin()
        f = trace(a)
        with self.assertRaises(ValueError):
            list(corroborate(f, trace(a), 1))
        s = trace(a * 0, phase=(2, 2), order="perturbed")
        for sheet, pair in corroborate(f, s, 1):
            self.assertFalse(pair.mutual)
            self.assertFalse(pair.restrict(sheet).quads.any())

    def test_ambiguous_second_surface(self):
        a = twin() * 0
        a[:, :, 6:9] = 1
        other = a * 0
        other[:, :, 5:7] = 1
        other[:, :, 8:10] = 1
        f = trace(a)
        s = trace(other, phase=(2, 2))
        [(sheet, pair)] = list(corroborate(f, s, 1))
        self.assertFalse(pair.mutual)
        self.assertGreater(pair.ambiguous, 0)
        self.assertFalse(pair.restrict(sheet).quads.any())


if __name__ == "__main__":
    unittest.main()
