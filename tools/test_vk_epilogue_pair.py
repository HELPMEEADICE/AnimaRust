"""CPU-only Vulkan A/B fixtures. No GPU query or worker process is allowed."""

from contextlib import redirect_stdout
import csv
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
# Windows SciPy probes the OS version on import. Load SSIM's dependency
# before the tests forbid subprocesses in the benchmark driver.
import scipy.ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vk_epilogue_pair as vk


class VulkanPairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        exe = self.root / "only-vulkan.exe"
        exe.write_bytes(b"vulkan")
        self.args = vk.parse_args(["--exe", str(exe), "--out", str(self.root / "out"),
                                   "--a70", str(self.root), "--references", str(self.root)])
        self.assertEqual(self.args.sizes, [768, 1024])
        self.args.a70 = self.root / "baseline"
        self.args.references = self.root / "forge"
        self.args.sizes = [768]
        self.case = vk.case_name(768)
        self.gpu = {"name": "Example", "uuid": "GPU-Z", "driver_version": "v1", "memory.used": "20",
                    "temperature.gpu": "50", "clocks.sm": "2650", "power.draw": "230", "utilization.gpu": "85"}
        self.precision = dict(mode="auto", dit="fp16", dit_blocks=28, sage=False, accelerated_bf16=False,
                              attention="FP16 cooperative", fallback=None,
                              gemm="round128 for dense 2048^3", packed_mlp_kernel="GELU [1536|2048,8192,2048]")
        self.calls = []
        self.bad_routes = self.bad_images = self.repeat = False

    @staticmethod
    def pixels(index):
        rgb = np.zeros((768, 768, 3), dtype=np.uint8)
        rgb[2, 3] = (84, 28, index)
        return rgb

    def fake_source(self, args, size, cache):
        rgb = self.pixels(0)
        files = ["dit", "text", "vae"]
        c = dict(case=self.case, files=files, device="Example", steps=12, cfg=4., shift=1., lora=[],
                 width=size, height=size, scheduler="normal", seed=1234, prompt="foo", negative="bar",
                 a70_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), a70_precision=self.precision,
                 limits=vk.read(vk.matrix.LIMITS)[0])
        return c, rgb

    def monitor(self, folder, argv, *, env, vk_large_epilogues=False):
        name, enabled = folder.parent.name, vk_large_epilogues
        self.assertEqual(name == "candidate", enabled)
        self.assertEqual(argv[:4], [str(self.args.exe), "benchmark", "--backend", "vulkan"])
        for flag, expected in (("attention", "fp16"), ("precision", "auto"), ("memory", "high"),
                               ("width", "768"), ("height", "768"), ("seed", "1234"), ("steps", "12"),
                               ("cfg", "4.0"), ("shift", "1.0"), ("sampler", "dpmpp-2m"),
                               ("scheduler", "normal"), ("benchmark-rgb-dir", str(folder / "rgb"))):
            self.assertEqual(argv[argv.index("--" + flag) + 1], expected)
        self.assertFalse({"--noise", "--reference", "--lora", "--nv-rng", "--serial-cfg"} & set(argv))
        count = int(argv[argv.index("--batch-size") + 1])
        self.calls.append((name, folder.name, count))
        start = time.time_ns() - 10**9
        child = vk.bench.worker_environment(env, argv, vk_large_epilogues=enabled)
        flags = {k: v for k, v in child.items() if k.upper().startswith("ANIMA_")}
        self.assertEqual(flags, {vk.bench.VK_LARGE: "1"} if enabled else {})
        if self.bad_routes and not enabled and folder.name == "vulkan-1":
            flags[vk.bench.VK_LARGE] = "1"
        vk.bench.write(folder / "launch.json", dict(argv=argv, cwd=str(Path.cwd()), env=flags))
        vk.bench.write(folder / "process.json", dict(started_ns=start, process_s=.001, returncode=0, warnings=[],
                                                    peak_gpu_device_mib=20., peak_process_rss_mib=1.,
                                                    peak_system_used_mib=2.))
        vk.bench.table(folder / "gpu.csv", [self.gpu])
        vk.bench.table(folder / "host.csv", [dict(peak_rss=vk.bench.MIB, system_used=2 * vk.bench.MIB)])
        initial = dict(self.precision, vulkan_large_epilogues_enabled=enabled, vulkan_large_epilogues=False,
                       vulkan_large_epilogue_dispatches=[])
        if enabled:
            initial.update(gemm="round128 for dense [2048|2304|4096|4608|8192,2048,2048]",
                           packed_mlp_kernel="GELU [1536|2048|2304|4096|4608|8192,8192,2048]")
        marker = vk.bench.VK_LARGE_MARKER + "\n" if enabled else ""
        if self.bad_routes and enabled and folder.name == "vulkan-1":
            marker = ""
        (folder / "stderr.log").write_text(marker + "Example precision: " + json.dumps(initial), "utf-8")
        counts = [dict(kernel="round128", mnk=[4608, 2048, 2048], count=2016),
                  dict(kernel="gelu128", mnk=[4608, 8192, 2048], count=336)]
        if self.bad_routes and enabled and folder.name == "vulkan-2":
            counts[0]["count"] -= 1
        precision = dict(initial, vulkan_large_epilogues=enabled,
                         vulkan_large_epilogue_dispatches=counts if enabled else [])
        (folder / "rgb").mkdir()
        jobs = []
        for i in range(count):
            duration = (4 if not i else 1) * (.9 if enabled else 1.)
            job = dict(backend="vulkan", device_name="Example", cfg_batch=2, condition_cache_hits=2 if i else 0,
                       precision=precision, seed=1234+i, memory="High", loras=[], merge_lora=False,
                       merged_matrices=0, vulkan_precise=False, started_unix_ns=start+100000, load_s=.2,
                       precision_init_s=.1, model_open_s=.1, gpu_init_s=.05, request_rgb_s=duration,
                       live_mib=.5, peak_mib=1., steps_s=[duration/15]*12, png_s=None if i else .1,
                       image_s=duration+.2, inference_s=duration+.01, denoise_s=.8*duration, text_s=.1*duration,
                       it_s=15/duration, vae_s=.1*duration)
            rgb = self.pixels(4 if self.repeat and i == 5 else i)
            if self.bad_routes and enabled and i == 8:
                job["condition_cache_hits"] = 0
            if self.bad_images and enabled and count > 1:
                if i == 0:
                    rgb = 255 - rgb
                elif i == 5:
                    rgb[1, 1, 1] += 1
                elif i == 8:
                    rgb = rgb[:-1]
            if not i:
                Image.fromarray(rgb).save(folder / ("first.png" if count == 1 else "first-0001.png"))
            (folder / "rgb" / f"{i}.rgb").write_bytes(rgb.tobytes())
            jobs.append(job)
        (folder / "stdout.log").write_text("\n".join(map(json.dumps, jobs)), "utf-8")

    def execute(self, expected):
        with (patch.object(vk, "source", side_effect=self.fake_source),
              patch.object(vk, "model_checks", return_value={}),
              patch.object(vk.bench, "gpu_sample", return_value=self.gpu),
              patch.object(vk.bench, "monitor", side_effect=self.monitor),
              patch.object(vk.platform, "platform", return_value="CPU fixture"),
              patch.object(vk.bench.subprocess, "Popen", side_effect=AssertionError("No worker")),
              patch.dict(os.environ, {vk.bench.VK_LARGE: "1", "ANIMA_OTHER": "1"}),
              redirect_stdout(StringIO())):
            self.assertEqual(vk.run(self.args), expected)
        summary = vk.read(self.args.out / "report.json")[0]
        self.assertEqual(summary["eligible"], not expected)
        return vk.read(self.args.out / self.case / "report.json")[0]

    def test_serial_aba_six_processes_and_16_pairs(self):
        report = self.execute(0)
        self.assertEqual([name for name, _, _ in self.calls],
                         ["baseline", "candidate", "candidate", "baseline", "baseline", "candidate"])
        self.assertEqual([n for _, _, n in self.calls], [1, 1, 1, 1, 14, 14])
        self.assertTrue(report["eligible"])
        self.assertFalse(report["strict_comparison"])
        self.assertTrue(all(p["rgb_exact"] for p in report["pairs"]))
        cold = [p for p in report["pairs"] if not p["index"]]
        self.assertEqual([p["candidate_forge_ssim"] for p in cold], [1.] * 3)
        hot = next(d for d in report["deltas"] if (d["phase"], d["metric"]) == ("hot", "request_rgb_s"))
        self.assertEqual((hot["n"], hot["candidate_over_baseline"], hot["candidate_faster"]), (10, .9, 10))
        for table, n in (("images", 32), ("steps", 384), ("pairs", 16), ("deltas", 12)):
            with (self.args.out / self.case / f"{table}.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), n)
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.execute(1)

    def test_corrupt_metadata_and_rgb_remain_ineligible(self):
        self.args.candidate_first = self.bad_routes = self.bad_images = True
        report = self.execute(1)
        self.assertEqual(self.calls[0][0], "candidate")
        self.assertNotIn("deltas", report)
        self.assertEqual(len(report["pairs"]), 16)
        self.assertTrue(report["pairs"][-1]["rgb_exact"])
        self.assertEqual(report["pairs"][7]["different_bytes"], 1)
        for key in ("opt-in environment", "opt-in marker", "dispatch counts", "request metadata",
                    "differs from A70", "Forge: rgb psnr_db", "Forge: rgb ssim", "RGB bytes", "reshape"):
            self.assertTrue(any(key in err for err in report["errors"]), key)

    def test_reverse_order_identical_stale_frames_are_ineligible(self):
        self.args.candidate_first = self.repeat = True
        report = self.execute(1)
        self.assertEqual([name for name, _, _ in self.calls],
                         ["candidate", "baseline", "baseline", "candidate", "candidate", "baseline"])
        self.assertTrue(all(p["rgb_exact"] for p in report["pairs"]))
        self.assertEqual(report["pairs"][7]["errors"], [
            f"{role} repeated RGB for distinct seeds 1238 and 1239" for role in vk.pair.ROLES])
        self.assertNotIn("deltas", report)

    def test_explicit_a55_archive_locks_report_and_requires_small_round128(self):
        args = vk.parse_args(["--exe", str(self.args.exe), "--references", str(self.root),
                              "--a55", str(self.root), "--out", str(self.root / "output")])
        self.assertIsNone(args.a70)
        args.references = self.args.references
        with self.assertRaisesRegex(ValueError, "fresh"):
            vk.run(args)
        base = self.root / self.case / "vulkan"
        base.mkdir(parents=True)
        vk.bench.write(base / "report.json", {})
        with self.assertRaisesRegex(ValueError, "locked A55 report"):
            vk.source(args, 768, {})
        old = dict(self.precision, gemm="mod2 / FP32 accumulation")
        a55 = dict(a55=str(base), a55_precision=old, width=768, height=768, steps=12)
        a70 = dict(a70_precision=dict(old, gemm="mod2 / round128 for dense 2048^3 / FP32 accumulation"),
                   width=768, height=768, steps=12)
        for enabled in (True, False):
            self.assertEqual(vk.plan(a55, enabled), vk.plan(a70, enabled))
        self.assertEqual(old["gemm"], "mod2 / FP32 accumulation")

    def test_a55_checks_complete_inventory_before_any_launch(self):
        self.assertEqual(vk.bench.sha256(vk.INVENTORY), vk.INVENTORY_SHA)
        with vk.INVENTORY.open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["phase"] == "trace"]
        self.assertEqual(len(rows), 130)
        for size in vk.A70:
            subset = [r for r in rows if r["width"] == str(size)]
            trace = self.root / str(size)
            trace.mkdir()
            # Reuse the original inventory with tiny fixture payloads.
            for row in subset:
                payload = row["metric"].encode()
                (trace / (row["metric"] + ".bin")).write_bytes(payload)
                row["trace_bytes"] = str(len(payload))
                row["sample_01"] = row["sample_02"] = hashlib.sha256(payload).hexdigest()
            table = self.root / f"{size}.csv"
            vk.bench.table(table, subset)
            with (patch.object(vk, "INVENTORY", table),
                  patch.object(vk, "INVENTORY_SHA", vk.bench.sha256(table))):
                self.assertEqual(vk.verify_a55_trace(trace, size)["trace_count"], 65)
                (trace / "step12.bin").write_bytes(b"step11")
                with self.assertRaisesRegex(ValueError, "step12"):
                    vk.verify_a55_trace(trace, size)
                (trace / "extra.bin").write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "trace inventory"):
                    vk.verify_a55_trace(trace, size)
                table.write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "CSV SHA256"):
                    vk.verify_a55_trace(trace, size)

    def test_1024_active_counts_and_initial_state(self):
        c = dict(width=1024, height=1024, steps=12, a70_precision=self.precision)
        for enabled, initial in ((False, False), (True, True)):
            plan = vk.plan(c, enabled, initial=initial)
            self.assertEqual(plan["vulkan_large_epilogues_enabled"], enabled)
            self.assertFalse(plan["vulkan_large_epilogues"])
            self.assertEqual(plan["vulkan_large_epilogue_dispatches"], [])
        plan = vk.plan(c, True)
        self.assertTrue(plan["vulkan_large_epilogues"])
        self.assertEqual(plan["vulkan_large_epilogue_dispatches"], [
            dict(kernel="round128", mnk=[8192, 2048, 2048], count=2016),
            dict(kernel="gelu128", mnk=[8192, 8192, 2048], count=336)])

    def test_changed_source_or_colliding_output_prevents_launch(self):
        base = self.args.a70 / self.case / "vulkan"
        base.mkdir(parents=True)
        vk.bench.write(base / "report.json", {})
        with patch.object(vk.bench, "gpu_sample", side_effect=AssertionError("No GPU")):
            with self.assertRaisesRegex(ValueError, "locked A70 report"):
                vk.run(self.args)
            for folder in (self.args.a70, self.args.references):
                with patch.dict(vars(self.args), out=folder / "test"), self.assertRaisesRegex(ValueError, "fresh"):
                    vk.run(self.args)
            with patch.dict(vars(self.args), sizes=[768, 768]), self.assertRaisesRegex(ValueError, "unique"):
                vk.run(self.args)
        self.assertFalse(self.args.out.exists())


if __name__ == "__main__":
    unittest.main()
