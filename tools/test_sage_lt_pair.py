"""CPU-only fixtures for the native CUDA baseline/candidate benchmark."""

from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sage_lt_pair as pair


class LtPairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.args = Namespace(reference=self.root / "ref", out=self.root / "run",
                              baseline=self.root / "base.exe", candidate=self.root / "other.exe",
                              candidate_first=False, same_plan=False)
        self.args.baseline.write_bytes(b"initial")
        self.args.candidate.write_bytes(b"candidate")
        self.args.reference.mkdir()
        forge = self.root / "installation/forge"
        forge.mkdir(parents=True)
        self.meta = dict(gpu="Example", models=["model", "text", "vae"],
                         args=dict(forge=str(forge), prompt="lake", negative="rain", seed=1234, width=1024,
                                   height=1024, steps=12, cfg=4., shift=1., scheduler="normal", sampler="dpmpp-2m",
                                   lora=[]))
        pair.bench.write(self.args.reference / "manifest.json", self.meta)
        self.gpu = dict(name="Example", uuid="GPU-abc", compute_cap="8.9", driver_version="driver")
        self.gpu.update({"temperature.gpu": "42", "clocks.sm": "2800", "utilization.gpu": "91",
                         "power.draw": "130", "memory.used": "20"})
        self.source = dict(resolution=[1024, 1024], rgb_sha256=hashlib.sha256(self.picture(0).tobytes()).hexdigest())
        self.launches = []
        self.corrupt = False

    def picture(self, i):
        image = Image.new("RGB", (self.meta["args"]["width"], self.meta["args"]["height"]))
        image.putpixel((2, 3), (57, 21, i))
        return image

    def job(self, role, i, started):
        plan = dict(mode="auto", sage=True, accelerated_bf16=True, dit_blocks=28, dit="bf16", residual="bf16",
                    source_text_weights=True, text="fp32-dense", sampler="fp32", quantized=False,
                    resolution=self.source["resolution"], condition_rows=512, fallback=None, gemm_plan=pair.PLANS[role],
                    attention="SageAttention SM89 INT8 E4M3FN", gemm="cuBLASLt BF16 FP32",
                    vae="BF16 FP32", vae_attention="BF16 FP32")
        t = (4 if i == 0 else 1) * (1.0 if role == "baseline" else .9)
        return dict(backend="cuda", device_name="Example", precision=plan, seed=1234+i,
                    cfg_batch=2, condition_cache_hits=2 if i else 0, memory="High", loras=[], merge_lora=False,
                    merged_matrices=0, started_unix_ns=started, gpu_init_s=.2, precision_init_s=.1, model_open_s=.2,
                    load_s=.5, live_mib=4, peak_mib=5, steps_s=[t/15]*12, png_s=None if i else .1, it_s=15/t,
                    image_s=t+.1, request_rgb_s=t, inference_s=t+.01, denoise_s=.8*t, text_s=.1*t, vae_s=.1*t)

    def fake_worker(self, folder, argv, *, env, check):
        self.assertFalse(check)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-abc")
        role = folder.name.split("-")[0]
        self.assertEqual(argv[:2], [str(getattr(self.args, role)), "benchmark"])
        self.assertFalse({"--noise", "--reference", "--nv-rng", "--lora"} & set(argv))
        flags = dict(zip(argv[2::2], argv[3::2], strict=True))
        w, h = self.source["resolution"]
        for key, value in dict(backend="cuda", device=0, width=w, height=h, seed=1234, cfg=4.,
                               shift=1., steps=12, precision="auto", sampler="dpmpp-2m", scheduler="normal",
                               memory="high", attention="sage", prompt="lake", negative="rain").items():
            self.assertEqual(flags["--" + key], str(value))
        self.assertEqual(flags["--benchmark-rgb-dir"], str(folder / "rgb"))
        count = int(flags["--batch-size"])
        self.launches.append((folder.name, count))
        started = time.time_ns() - 10**9
        (folder / "cuda-cache").mkdir()
        command = dict(argv=argv, cwd=str(Path.cwd()), env=dict(CUDA_VISIBLE_DEVICES="GPU-abc",
                                                               CUDA_CACHE_PATH=str(folder / "cuda-cache")))
        pair.bench.write(folder / "launch.json", command)
        pair.bench.write(folder / "process.json", dict(started_ns=started, returncode=0, warnings=[], process_s=.001,
                                                      peak_process_rss_mib=10., peak_gpu_device_mib=20.,
                                                      peak_system_used_mib=30.))
        gpu = self.gpu if not self.corrupt or folder.name != "baseline-2" else dict(self.gpu, uuid="other")
        pair.bench.table(folder / "gpu.csv", [self.gpu, gpu])
        pair.bench.table(folder / "host.csv", [dict(elapsed_s=.0005, peak_rss=10*pair.bench.MIB,
                                                   system_used=30*pair.bench.MIB)])
        (folder / "rgb").mkdir()
        jobs = []
        for i in range(count):
            job = self.job(role, i, started + 100_000)
            if role == getattr(self, "compact_role", None):
                job["precision"]["text_weight_cache"] = pair.COMPACT
            image = self.picture(i)
            if self.corrupt and folder.name == "candidate-3":
                if i == 0:
                    image = self.picture(42)
                elif i == 4:
                    job["precision"]["gemm_plan"] = pair.BASE
                elif i == 5:
                    job["condition_cache_hits"] = 0
                elif i == 6:
                    job["precision"]["normalization"] = "changed"
                elif i == 7:
                    image = self.picture(56)
                elif i == 8:
                    job["seed"] += 1
            jobs.append(job)
            if not i:
                image.save(folder / ("first.png" if count == 1 else "first-0001.png"))
            if not self.corrupt or i != 9 or role != "baseline":
                (folder / "rgb" / f"{i}.rgb").write_bytes(image.tobytes())
        (folder / "stdout.log").write_text("\n".join(map(json.dumps, jobs)), "utf-8")
        (folder / "stderr.log").write_text("Example precision: " + json.dumps(jobs[0]["precision"]), "utf-8")

    def execute(self, code):
        argv = [sys.executable, "-I", "-B", "tools/sage_lt_pair.py", "--baseline", str(self.args.baseline),
                "--candidate", str(self.args.candidate), "--reference", str(self.args.reference),
                "--out", str(self.args.out)]
        if self.args.candidate_first:
            argv.append("--candidate-first")
        if self.args.same_plan:
            argv.append("--same-plan")
        if getattr(self.args, "compact_text", False):
            argv.append("--compact-text")
        if getattr(self.args, "resolution", None):
            argv.extend(["--resolution", *map(str, self.args.resolution)])
        with (patch.object(pair, "verify_source", return_value=(self.meta, self.source)),
              patch.object(sys, "orig_argv", argv),
              patch.object(pair.platform, "platform", return_value="Windows"),
              patch.object(pair.bench, "gpu_sample", return_value=self.gpu),
              patch.object(pair.bench, "monitor", side_effect=self.fake_worker),
              patch.object(pair.bench.subprocess, "Popen", side_effect=AssertionError("unexpected worker")),
              redirect_stdout(StringIO())):
            self.assertEqual(pair.run(self.args), code)
        return json.loads((self.args.out / "report.json").read_bytes())

    def replay(self, out, code=0):
        args = pair.parse_args(["--audit-existing", str(self.args.out), "--out", str(out)])
        with (patch.object(pair, "verify_source", return_value=(self.meta, self.source)),
              patch.object(pair.bench, "gpu_sample", side_effect=AssertionError("no GPU")),
              patch.object(pair.bench, "monitor", side_effect=AssertionError("no live worker")),
              patch.object(pair.bench.subprocess, "Popen", side_effect=AssertionError("no subprocess")),
              redirect_stdout(StringIO())):
            self.assertEqual(pair.run(args), code)
        return json.loads((out / "report.json").read_bytes())

    def test_compact_reaudit(self):
        self.args.same_plan = self.args.compact_text = True
        self.compact_role = "candidate"
        with patch.object(pair, "PLANS", dict.fromkeys(pair.ROLES, pair.BASE)):
            self.execute(0)
        report = self.replay(self.root / "offline")
        self.assertEqual(report["config"]["text_weight_cache"], dict(baseline=None, candidate=pair.COMPACT))

    def test_compact_rejects_swapped_roles(self):
        self.args.same_plan = self.args.compact_text = True
        self.compact_role = "baseline"
        with patch.object(pair, "PLANS", dict.fromkeys(pair.ROLES, pair.BASE)):
            self.assertIn("text weight cache", str(self.execute(1)["errors"]))

    def test_same_plan_rectangle_reaudit(self):
        self.args.same_plan = True
        self.args.resolution = [832, 1216]
        self.meta["args"].update(width=832, height=1216)
        self.source.update(resolution=[832, 1216],
                           rgb_sha256=hashlib.sha256(self.picture(0).tobytes()).hexdigest())
        with patch.object(pair, "PLANS", dict.fromkeys(pair.ROLES, pair.BASE)):
            self.execute(0)
        report = self.replay(self.root / "offline")
        self.assertEqual(report["config"]["source"]["resolution"], [832, 1216])

    def test_wrong_orientation_and_shape_specific_tile(self):
        self.args.resolution = [1216, 832]
        self.source.update(resolution=[832, 1216])
        with patch.object(pair, "verify_source", return_value=(self.meta, self.source)):
            with self.assertRaisesRegex(ValueError, "identical Lt plans"):
                pair.configure(self.args)
            self.args.same_plan = True
            with self.assertRaisesRegex(ValueError, "1216x832"):
                pair.configure(self.args)
            self.source.update(resolution=self.args.resolution)
            with self.assertRaisesRegex(ValueError, "request geometry"):
                pair.configure(self.args)

    def test_same_plan_rejects_tile_change(self):
        self.args.same_plan = True
        report = self.execute(1)
        self.assertIn("cuBLASLt plan", str(report["errors"]))

    def test_same_plan_reaudit(self):
        self.args.same_plan = True
        with patch.object(pair, "PLANS", dict.fromkeys(pair.ROLES, pair.BASE)):
            self.execute(0)
        report = self.replay(self.root / "offline")
        self.assertEqual(report["config"]["gemm_plans"], dict.fromkeys(pair.ROLES, pair.BASE))

    def test_offline_reaudit_reconstructs_two_first_rows_without_writes(self):
        self.args.candidate_first = True
        old = self.execute(0)
        source, out = self.args.out, self.root / "offline"
        for role in pair.ROLES:
            self.assertTrue((source / f"{role}-3" / "first-0001.png").exists())
        old.update(eligible=False, errors=["Launch 3 index 0: missing first.png"],
                   images=[r for r in old["images"] if r["launch"] != 3 or r["index"]])
        (source / "report.json").write_text(json.dumps(old), "utf-8")
        before = pair.source_hashes(source)
        mtimes = {name: (source / name).stat().st_mtime_ns for name in before}
        report = self.replay(out)
        self.assertTrue(report["eligible"])
        self.assertEqual(report["audit_existing"]["previous_errors"], old["errors"])
        self.assertEqual(report["audit_existing"]["source_sha256"], before)
        self.assertEqual(report["deltas"], old["deltas"])
        self.assertEqual(report["pairs"], old["pairs"])
        self.assertEqual(len(report["images"]), 32)
        self.assertEqual(pair.source_hashes(source), before)
        self.assertEqual({name: (source / name).stat().st_mtime_ns for name in before}, mtimes)
        for bad in (out, source, source / "new", self.args.reference / "new", self.root / "installation/new"):
            with self.assertRaisesRegex(ValueError, "fresh"):
                self.replay(bad)

    def test_offline_rejects_drift_and_retains_failures(self):
        self.execute(0)
        source, out = self.args.out, self.root / "offline"
        with patch.dict(self.source, rgb_sha256="altered"), self.assertRaisesRegex(ValueError, "archived run"):
            self.replay(out)
        self.args.candidate.write_bytes(b"updated")
        with self.assertRaisesRegex(ValueError, "archived run"):
            self.replay(out)
        self.args.candidate.write_bytes(b"candidate")
        self.assertFalse(out.exists())
        cmd = source / "candidate-2/launch.json"
        cmd.write_text(cmd.read_text("utf-8").replace("--width", "--changed"), "utf-8")
        raw = source / "baseline-1/host.csv"
        raw.write_text(raw.read_text("utf-8").replace(str(10*pair.bench.MIB), "1"), "utf-8")
        (source / "candidate-3/results.json").write_text("[]", "utf-8")
        (source / "baseline-3/stderr.log").write_text("", "utf-8")
        (source / "baseline-3/rgb/8.rgb").write_bytes(self.picture(9).tobytes())
        report = self.replay(out, 1)
        self.assertFalse(report["eligible"])
        self.assertNotIn("deltas", report)
        for key in ("worker command", "recorded peaks", "results vs stdout", "stderr precision", "RGB bytes"):
            self.assertTrue(any(key in error for error in report["errors"]), key)

    def test_offline_mode_rejects_overrides(self):
        opts = ["--audit-existing", str(self.root), "--out", str(self.args.out)]
        for extra in (["--candidate-first"], ["--reference", str(self.args.reference)]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                pair.parse_args(opts + extra)

    def test_six_independent_processes_and_16_pairs(self):
        report = self.execute(0)
        self.assertEqual(self.launches, [("baseline-1", 1), ("candidate-1", 1), ("candidate-2", 1),
                                         ("baseline-2", 1), ("baseline-3", 14), ("candidate-3", 14)])
        self.assertTrue(report["eligible"])
        self.assertFalse(report["strict_comparison"])
        self.assertEqual(len(report["processes"]), 6)
        self.assertEqual(len(report["images"]), 32)
        self.assertEqual(len(report["pairs"]), 16)
        self.assertTrue(all(p["rgb_exact"] and not p["errors"] for p in report["pairs"]))
        self.assertEqual(len({p["command"]["env"]["CUDA_CACHE_PATH"] for p in report["processes"]}), 6)
        hot = next(r for r in report["deltas"] if r["phase"] == "hot" and r["metric"] == "request_rgb_s")
        self.assertEqual((hot["n"], hot["candidate_faster"], hot["candidate_over_baseline"]), (10, 10, .9))
        self.assertAlmostEqual(hot["paired_median_delta_s"], -.1)
        for name, total in (("images", 32), ("steps", 384), ("deltas", 12), ("pairs", 16)):
            with (self.args.out / f"{name}.csv").open(encoding="utf-8") as f:
                self.assertEqual(len(list(csv.DictReader(f))), total)
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.execute(0)

    def test_reverse_order_and_preserve_all_failures(self):
        self.corrupt = self.args.candidate_first = True
        report = self.execute(1)
        self.assertEqual([k for k, _ in self.launches[::2]], ["candidate-1", "baseline-2", "candidate-3"])
        self.assertFalse(report["eligible"])
        self.assertNotIn("deltas", report)
        self.assertFalse((self.args.out / "summary.csv").exists())
        self.assertEqual(len(report["pairs"]), 16)
        self.assertEqual([p["index"] for p in report["pairs"] if p["errors"]], [0, 4, 5, 6, 7, 8, 9])
        for key in ("GPU/driver", "Forge", "cuBLASLt plan", "condition cache", "metadata",
                    "seed", "RGB bytes differ", "RGB inventory"):
            self.assertTrue(any(key in message for message in report["errors"]), key)
        self.assertTrue(report["pairs"][-1]["rgb_exact"])

    def test_reject_unexpected_executables_and_capture_before_launch(self):
        for change in (dict(candidate=self.args.baseline), dict(out=self.args.reference / "test")):
            with patch.dict(vars(self.args), change), self.assertRaises(ValueError):
                self.execute(1)
        with patch.dict(self.source, resolution=[768, 768]), self.assertRaisesRegex(ValueError, "1024"):
            self.execute(1)
        with patch.dict(self.gpu, compute_cap="7.5"), self.assertRaisesRegex(ValueError, "SM89"):
            self.execute(1)
        self.assertFalse(self.launches)
        self.assertFalse(self.args.out.exists())


if __name__ == "__main__":
    unittest.main()
