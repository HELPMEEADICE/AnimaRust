"""Unit tests for numerical diagnostics. Run from this folder with unittest."""
import json
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from compare import check, compare, metrics
from check_reports import verify
from isolate_steps import analyze
from solver_matrix import check_report, stages


class ComparisonTests(unittest.TestCase):
    def test_exact_rgb_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv, trace = Path(tmp) / "report.csv", Path(tmp) / "trace.jsonl"
            csv.write_text("stage,rmse,psnr_db\nrgb,0,inf\n", "utf-8")
            trace.write_text(json.dumps({"stage": "rgb", "metrics": {"rmse": 0, "psnr_db": "inf"}}))
            self.assertEqual(verify(csv, trace), (1, 0.0))
            csv.write_text("stage,rmse,psnr_db\nrgb,0.01,inf\n", "utf-8")
            with self.assertRaisesRegex(ValueError, "non-zero"):
                verify(csv, trace)

    def test_solver_plan_and_complete_trace(self):
        params = {"steps": 8, "seed": 1234}
        rows = [{"stage": key, "metrics": {}} for key in sorted(stages(8))]
        self.assertEqual(len(rows), 51)
        summary = dict(backend="vulkan", seed=1234, vulkan_precise=True,
                       precision=dict(mode="precise", gemm="cooperative", attention="compensated"))
        self.assertTrue(check_report(rows + [summary], params, "vulkan", False)[2])
        for key in ("block27", "neg_qwen_ids", "step8", "rgb"):
            partial = [r for r in rows if r["stage"] != key]
            _, missing, valid = check_report(partial + [summary], params, "vulkan", False)
            self.assertFalse(valid)
            self.assertEqual(missing, {key})
        self.assertFalse(check_report(rows + [rows[0], summary], params, "vulkan", False)[2])
        summary["precision"]["mode"] = "auto"
        self.assertFalse(check_report(rows + [summary], params, "vulkan", False)[2])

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

    def test_replay_detects_stale_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref, native, replay = [Path(tmp) / role for role in ("ref", "native", "replay")]
            for directory, value in zip((ref, native, replay), (1.0, 2.0, 1.5)):
                directory.mkdir()
                np.array([value], "<f4").tofile(directory / "step1.bin")
            start = np.array([0], "<f4").tobytes()
            (native / "noise.bin").write_bytes(start)
            manifest = {"args": {"steps": 1}, "sources": {}, "shapes": {"noise": [1]}}
            (ref / "manifest.json").write_text(json.dumps(manifest), "utf-8")
            manifest.update(step_inputs_sha256={"noise": hashlib.sha256(start).hexdigest()},
                            sigmas=[1.0, 0.0])
            (replay / "manifest.json").write_text(json.dumps(manifest), "utf-8")
            row = analyze(ref, native, replay)[0]
            self.assertEqual(row["free_rmse"], 1.0)
            self.assertEqual(row["local_rmse"], 0.5)
            with self.assertRaisesRegex(ValueError, "local diagnostics"):
                compare(replay, native)
            (native / "noise.bin").write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "Stale"):
                analyze(ref, native, replay)


if __name__ == "__main__":
    unittest.main()
