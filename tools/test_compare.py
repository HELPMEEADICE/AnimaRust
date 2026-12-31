"""Unit tests for numerical diagnostics. Run from this folder with unittest."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from compare import check, compare, metrics


class ComparisonTests(unittest.TestCase):
    def test_scalar_metrics_and_zero_norm(self):
        row = metrics(np.array([3, 4]), np.array([0, 0]))
        self.assertEqual(row["max_abs"], 4)
        self.assertAlmostEqual(row["mean_abs"], 3.5)
        self.assertAlmostEqual(row["rmse"], np.sqrt(12.5))
        self.assertEqual(row["relative_rmse"], 1)
        self.assertEqual(row["cosine"], 0)
        self.assertTrue(check("step2", row, {"step": {"cosine": 0.95}}))
        self.assertFalse(check("step2", row, {"step": {"rmse": 4}}))

    def test_rgb_channels_and_psnr(self):
        a = np.zeros((12, 13, 3))
        b = a.copy()
        b[:, :, 0] = 255
        row = metrics(a, b, image=True)
        self.assertAlmostEqual(row["psnr_db"], 10 * np.log10(3))
        self.assertAlmostEqual(row["ssim"], (2 + 1e-4 / 1.0001) / 3)
        self.assertEqual(metrics(a, a, image=True)["psnr_db"], "inf")

    def test_reject_invalid_data(self):
        with self.assertRaises(ValueError):
            metrics(np.ones(2), np.array([np.nan, 1]))
        with self.assertRaises(ValueError):
            metrics(np.array([3, 2]), np.array([1]))
        with self.assertRaises(ValueError):
            metrics(np.array([]), np.array([]))

    def test_report_checks_file_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shape = (16, 16, 3)
            manifest = {"shapes": {"rgb": shape, "qwen_ids": [1]}, "args": {"model": "example"}}
            (root / "manifest.json").write_text(json.dumps(manifest), "utf-8")
            np.ones(shape, "<f4").tofile(root / "rgb.bin")
            np.ones(1, "<f4").tofile(root / "qwen_ids.bin")
            Image.new("RGB", (16, 16)).save(root / "image.png")
            report = compare(root, root, png=root / "image.png")
            self.assertTrue(report["errors"])
            self.assertTrue(report["full_trace"])
            self.assertFalse(compare(root, root, stages=["rgb"])["full_trace"])
            with (root / "qwen_ids.bin").open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                compare(root, root)


if __name__ == "__main__":
    unittest.main()
