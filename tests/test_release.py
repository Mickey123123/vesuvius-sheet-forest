"""An end-to-end reconstruction of the small real demo and negative checks."""

import contextlib
import hashlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from examples.check_demo import run
from sheets.__main__ import main
from VERIFY import verify


class ReleaseTests(unittest.TestCase):
    def test_section(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            demo = folder / "demo"
            with contextlib.redirect_stdout(io.StringIO()):
                main(
                    [
                        "--demo",
                        "--minimum",
                        "512",
                        "--point-xyz",
                        "4414",
                        "2620",
                        "9600",
                        "--flatten",
                        "--out",
                        str(demo),
                    ]
                )
            self.assertGreater(verify(demo), 8)
            q = run(demo, folder / "section.png")
            self.assertEqual((q["vertices"], q["cells"], q["section_points"]), (6256, 6097, 92))
            self.assertLess(q["maximum_depth_error"], 0.004)
            self.assertGreater(q["flat_vertices"], 7100)
            with Image.open(folder / "section.png") as im:
                self.assertEqual(im.size, (1544, 688))
            with self.assertRaises(FileExistsError):
                run(demo, folder / "section.png")
            depth = next((demo / "sheet-0003").glob("*-measured.tifxyz/y.tif"))
            with Image.open(depth) as im:
                values = np.array(im)
            idx = np.unravel_index(np.flatnonzero(values > 0)[1000], values.shape)
            values[idx] += 0.5
            Image.fromarray(values).save(depth)
            with self.assertRaisesRegex(ValueError, "Content changed"):
                verify(demo)
            with self.assertRaises(ValueError):
                run(demo, None)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            child = folder / "package"
            child.mkdir()
            (child / "file").write_bytes(b"demo")
            (folder / "file").write_bytes(b"demo")
            sig = hashlib.sha256(b"demo").hexdigest()
            manifest = child / "SHA256SUMS"
            line = f"{sig}  file\n"
            manifest.write_text(line)
            self.assertEqual(verify(child), 1)
            for record in ("", line + line, f"{sig}  ../file\n", f"{sig}  ./file\n", "bad  file\n"):
                manifest.write_text(record)
                with self.assertRaises(ValueError):
                    verify(child)
