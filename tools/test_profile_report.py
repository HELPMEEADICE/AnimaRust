"""CPU fixtures for native CUDA event and Vulkan timestamp reports."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_report as profiler


def sample(image, stage, name, ms, count=1, size=0, op=""):
    return dict(image=image, stage=stage, name=name, ms=ms, count=count, transfer_bytes=size, op=op)


def capture(backend="cuda"):
    name = "cublas.gemm_ex" if backend == "cuda" else "packed"
    counts = (dict(copies=3, kernel_launches=1, blas_calls=6) if backend == "cuda"
              else dict(copies=3, dispatches=7, barriers=12))
    return dict(
        version=1, backend=backend, device="test", counts=counts, errors=[],
        gpu=[sample(0, "init", "upload", 500, size=128),
             sample(1, "dit", name, 100, op="Gemm"),
             sample(2, "dit", name, 3, count=2, op="Gemm"),
             sample(3, "dit", name, 2, count=2, op="Gemm"),
             sample(3, "dit", name, 1, op="HalfGemm"),
             sample(2, "vae", "silu", 2),
             sample(2, "vae", "concat", 1, size=16),
             sample(3, "vae", "download", 1, size=32)],
        stage_wall=[sample(0, "init", "wall", 1000), sample(2, "dit", "wall", 1),
                    sample(3, "vae", "wall", 3)],
        host=[sample(2, "dit", "sync", 100), sample(2, "dit", "events.collect", 10)])


class ProfileReport(unittest.TestCase):
    def test_clocks_are_separate_and_shapes_are_preserved(self):
        for backend in ("cuda", "vulkan"):
            with self.subTest(backend=backend):
                result = profiler.rank("capture", capture(backend), skip=1)
                self.assertEqual(result["selected_images"], [2, 3])
                self.assertEqual(result["all_counts"]["copies"], 3)
                first = result["gpu"][0]
                self.assertEqual(first["op"], "Gemm")
                self.assertEqual(first["count"], 4)
                self.assertEqual(first["ms_per_image"], 2.5)
                self.assertEqual(first["us_per_call"], 1250)
                self.assertEqual(first["percent"], 50)
                self.assertEqual(result["stage_wall"][0]["percent"], 75)
                self.assertTrue(all(row["percent"] is None for row in result["host"]))
                stages = result["gpu_stages"]
                self.assertEqual([r["percent"] for r in stages], [60, 40])
                self.assertEqual(stages[1]["transfer_bytes"], 48)

    def test_cublaslt_is_a_library_command(self):
        profile = capture()
        profile["gpu"][2]["name"] = "cublaslt.mlp"
        profile["gpu"][4]["name"] = "cublaslt.sgemm_bias"
        profiler.validate(profile)
        profile["counts"]["blas_calls"] -= 1
        with self.assertRaisesRegex(ValueError, "blas_calls"):
            profiler.validate(profile)

    def test_standalone_zero_and_empty_selection(self):
        profile = capture()
        profile.update(gpu=profile["gpu"][:1], host=[], stage_wall=[], counts=dict(copies=1))
        profile["gpu"][0]["ms"] = 0
        result = profiler.rank("op", profile)
        self.assertEqual(result["selected_images"], [0])
        self.assertIsNone(result["gpu"][0]["percent"])
        for skip in (-1, 1):
            with self.assertRaises(ValueError):
                profiler.rank("op", profile, skip)

    def test_invalid_or_partial_measurements(self):
        for field, value in (("version", 2), ("backend", "cpu"), ("errors", ["events lost"]),
                             ("gpu", []), ("host", None), ("counts", {})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                profiler.validate(dict(capture(), **{field: value}))
        for field, value in (("ms", float("nan")), ("ms", float("inf")), ("ms", -1),
                             ("image", -1), ("count", 0), ("count", True),
                             ("transfer_bytes", -1), ("name", None)):
            profile = capture()
            profile["gpu"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                profiler.validate(profile)

    def test_failed_command_reconciliation_even_when_skipping(self):
        for backend in ("cuda", "vulkan"):
            for field in capture(backend)["counts"]:
                profile = capture(backend)
                profile["counts"][field] -= 1
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    profiler.rank("capture", profile, skip=2)

    def test_preserve_sources_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as temp, patch("builtins.print"):
            root = Path(temp)
            files = [root / "cuda.json", root / "vulkan.json"]
            for path in files:
                path.write_text(json.dumps(capture(path.stem)), encoding="utf-8")
            out = root / "report"
            argv = ["--skip", "1", "--out", str(out), *map(str, files)]
            profiler.main(argv)
            output = out / "rankings.json"
            previous = output.read_bytes()
            reports = json.loads(previous)
            self.assertEqual([r["backend"] for r in reports], ["cuda", "vulkan"])
            self.assertEqual(reports[1]["sha256"], hashlib.sha256(files[1].read_bytes()).hexdigest())
            with (out / "rankings.csv").open(encoding="utf-8", newline="") as file:
                self.assertEqual({r["clock"] for r in csv.DictReader(file)}, set(profiler.CLOCKS))
            with (out / "gpu_stages.csv").open(encoding="utf-8", newline="") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 4)
            with self.assertRaises(FileExistsError):
                profiler.main(argv)
            self.assertEqual(output.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
