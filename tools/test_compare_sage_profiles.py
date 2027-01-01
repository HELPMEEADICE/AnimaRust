"""CPU-only paired profile fixtures with isolated synthetic inventories."""

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_sage_profiles as tool


def event(image, name, ms, *, count=1, size=0, stage="sage.self.attention"):
    return dict(image=image, stage=stage, name=name, ms=ms, count=count, transfer_bytes=size, op="")


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False), "utf-8")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class SageProfiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.out = self.root / "summary"
        self.base, self.cand = self.root / "old", self.root / "new"
        self.anchors, self.signatures = {}, {}
        self.fixture(self.base, 768)
        self.fixture(self.cand, 768, True)
        for guard in (patch.object(tool.bench, "gpu_sample", side_effect=AssertionError("No GPU")),
                      patch.object(tool.bench.subprocess, "Popen", side_effect=AssertionError("No worker"))):
            guard.start()
            self.addCleanup(guard.stop)

    def fixture(self, root, size, candidate=False):
        (root / "rgb").mkdir(parents=True)
        files = [str(self.root / "forge/app/models" / rel) for rel in tool.bench.FILES]
        c = dict(exe="test", files=files, solver="dpmpp-2m", scheduler="normal", prompt=tool.bench.PROMPT,
                 negative=tool.bench.NEGATIVE, seed=1234, cfg=4., shift=1., width=size, height=size, steps=12,
                 precision="auto", memory="high", attention="auto", dit_precision=None, text_precision=None,
                 vae_precision=None, rng="CPU", serial_cfg=False, noise=None, lora=[], paired_requests=True)
        save(root / "argv.json", tool.bench.native_command(c, "cuda", 2, root)[1:])
        plan = dict(mode="auto", sage=True, accelerated_bf16=True, dit_blocks=28, dit="bf16", residual="bf16",
                    source_text_weights=True, text="fp32-dense", sampler="fp32", quantized=False,
                    resolution=[size, size], condition_rows=512, fallback=None,
                    attention="SageAttention SM89 INT8 E4M3FN", gemm="cuBLASLt BF16 FP32",
                    vae="BF16 FP32", vae_attention="BF16 FP32")
        (root / "diagnostics.log").write_text("Example precision: " + json.dumps(plan), "utf-8")
        profile = dict(version=1, backend="cuda", device="Example", errors=[], gpu=[], host=[],
                       counts=dict(kernel_launches=672, blas_calls=2, copies=2),
                       stage_wall=[event(0, "wall", 5., stage="init")])
        jobs = []
        for i in range(2):
            pixels = Image.new("RGB", (size, size))
            pixels.putpixel((1, 1), (50, 100, i))
            if not i:
                pixels.save(root / "first-0001.png")
            (root / f"rgb/{i}.rgb").write_bytes(pixels.tobytes())
            self.anchors[size, i + 1] = tool.digest(pixels.tobytes())
            jobs.append(dict(backend="cuda", device_name="Example", memory="High", cfg_batch=2,
                             seed=1234 + i, condition_cache_hits=2 if i else 0, loras=[], merge_lora=False,
                             merged_matrices=0, started_unix_ns=5000 if candidate else 1000,
                             precision=plan, png_s=None if i else .1, steps_s=[.025]*12, text_s=.1,
                             denoise_s=.3, vae_s=.1, request_rgb_s=.5, inference_s=.51))
            t = (12. if candidate else 24.) * (1 if i else 2)
            profile["gpu"].extend([event(i+1, "sage.quant_v", t, count=336),
                                   event(i+1, "cublaslt.sage.qkv", 15.),
                                   event(i+1, "sage.output", 1., size=size)])
            profile["host"].extend([event(i+1, "kernel.enqueue", 3., count=336),
                                    event(i+1, "blas.enqueue", 1.), event(i+1, "copy", .5)])
            profile["stage_wall"].append(event(i+1, "wall", 490.))
        (root / "stdout.jsonl").write_text("\n".join(map(json.dumps, jobs)), "utf-8")
        self.signatures[size] = tool.inventory(profile)
        save(root / "events.json", profile)

    def execute(self, base=None, cand=None):
        with (patch.object(tool, "references", return_value=self.anchors),
              patch.dict(tool.INVENTORIES, self.signatures)):
            return tool.run(base or [self.base], [self.cand] if cand is None else cand, self.out)

    def test_exact_comparison_two_resolutions_and_clock_scopes(self):
        base2, cand2 = self.root / "old2", self.root / "new2"
        self.fixture(base2, 1024)
        self.fixture(cand2, 1024, True)
        report = self.execute([self.base, base2], [cand2, self.cand])
        self.assertTrue(report["rgb_exact"])
        self.assertFalse(report["strict_comparison"])
        self.assertEqual(report["sizes"], [768, 1024])
        rows = csv_rows(self.out / "events.csv")
        self.assertEqual(len(rows), 30)
        self.assertEqual([r["phase"] for r in rows if r["image"] == "0"], ["initialization"]*2)
        self.assertTrue(all(not r["baseline_percent"] and not r["candidate_percent"]
                            for r in rows if r["clock"] == "host"))
        hot = next(r for r in rows if r["name"] == "sage.quant_v" and r["image"] == "2")
        self.assertEqual((hot["phase"], hot["seed"], hot["count"]), ("repeat", "1235", "336"))
        self.assertEqual((hot["baseline_rank"], hot["candidate_rank"]), ("1", "2"))
        self.assertEqual(float(hot["candidate_minus_baseline_ms"]), -12.)
        self.assertEqual(float(hot["candidate_over_baseline"]), .5)
        self.assertEqual(float(hot["baseline_percent"]), 60.)
        self.assertEqual(len(csv_rows(self.out / "sources.csv")), 4)
        images = csv_rows(self.out / "images.csv")
        self.assertNotIn("host", {r["metric"] for r in images})
        self.assertEqual({r["baseline_ms"] for r in images if r["metric"] == "request_rgb"}, {"500.0"})
        self.assertEqual(len(csv_rows(self.out / "gpu_stages.csv")), 4)
        for path in self.out.iterdir():
            self.assertNotIn(str(self.root), path.read_text("utf-8"))
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.execute()

    def test_rgb_anchors_and_baseline_only(self):
        self.assertEqual(len(tool.references()), 4)
        report = self.execute(cand=[])
        self.assertFalse(report["comparison"])
        self.assertIsNone(report["rgb_exact"])
        self.assertTrue(all(not r["candidate_ms"] for r in csv_rows(self.out / "events.csv")))

    def test_reject_command_drift_missing_seed_and_unmatched_resolution(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.execute(cand=[self.base])
        other = self.root / "other"
        self.fixture(other, 1024, True)
        with self.assertRaisesRegex(ValueError, "resolutions"):
            self.execute(cand=[other])
        path = self.cand / "argv.json"
        argv = tool.read(path)[0]
        for flag, value in (("--sampler", "euler"), ("--cfg", "5"), ("--height", "1024"),
                            ("--prompt", "changed"), ("--attention", "fp16"), ("--seed", "1235")):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "benchmark command"):
                changed = argv.copy()
                changed[changed.index(flag) + 1] = value
                save(path, changed)
                self.execute()
        save(path, argv)
        path = self.cand / "stdout.jsonl"
        path.write_text(path.read_text("utf-8").splitlines()[0], "utf-8")
        with self.assertRaisesRegex(ValueError, "image count"):
            self.execute()
        self.assertFalse(self.out.exists())

    def test_missing_events_and_corrected_totals_still_fail(self):
        path = self.cand / "events.json"
        original = tool.read(path)[0]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            save(path, dict(original, stage_wall=original["stage_wall"] * 2))
            self.execute()
        with self.assertRaisesRegex(ValueError, "enqueues"):
            save(path, dict(original, host=original["host"][:-1]))
            self.execute()
        # Drop both copy markers and adjust the reported count: reconciliation
        # alone cannot detect that the pipeline was truncated.
        incomplete = dict(original, host=original["host"][:-1], gpu=original["gpu"][:-1],
                          counts=dict(original["counts"], copies=1))
        with self.assertRaisesRegex(ValueError, "inventory"):
            save(path, incomplete)
            self.execute()
        self.assertFalse(self.out.exists())

    def test_first_png_repeat_rgb_and_forged_cache_hits(self):
        path = self.cand / "stdout.jsonl"
        lines = path.read_text("utf-8")
        path.write_text(lines.replace('"condition_cache_hits": 2', '"condition_cache_hits": 0'), "utf-8")
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.execute()
        path.write_text(lines, "utf-8")
        path = self.cand / "rgb/1.rgb"
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + b"\x01")
        with self.assertRaisesRegex(ValueError, "A68s raw RGB"):
            self.execute()
        path.write_bytes(raw)
        Image.new("RGB", (768, 768)).save(self.cand / "first-0001.png")
        with self.assertRaisesRegex(ValueError, "First PNG"):
            self.execute()
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
