"""CPU-only capture fixtures. No worker executable, model loader or device is used."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_bench_images as audit
from check_bench_images import bench


class BenchmarkImages(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "run"
        self.out = self.root / "audit"
        self.gpu = dict(name="Fixture", uuid="gpu", driver_version="fixture-1")
        self.grid = [1., .5, 0.]

    def capture(self, save=True, fail=False, legacy=False):
        fake = self.root / "fake"
        fake.write_bytes(b"fixture")
        argv = ["fixture", "--out", str(self.source), "--forge", str(self.root / "install/forge"),
                "--width", "16", "--height", "16", "--steps", "2", "--prompt", "lake",
                "--negative", "cloud", "--model", str(fake), "--text-encoder", str(fake),
                "--vae", str(fake), "--exe", str(fake), "--inputs", str(fake)]
        if save:
            argv.append("--save-images")

        def create(folder, engine, count, command):
            jobs = []
            for i in range(count):
                seed = 1234 + i
                y = 0 if fail and i in (4, 6) and engine == "cuda" else 200
                image = Image.new("RGB", (16, 16), (y, y, y))
                image.putpixel((i, 1), (1, 2, 3))
                if save or not i:
                    image.save(folder / bench.image_name(engine, i, count))
                job = dict(backend=engine, seed=seed, device_name="Fixture",
                           png_s=.1 if save or not i else None, text_s=.1, denoise_s=.2,
                           vae_s=.1, it_s=10, inference_s=.4, peak_mib=3, steps_s=[.1, .1])
                if engine == "forge":
                    job.update(rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                               noise_sha256=[str(seed)], cfg_batches=[2, 2],
                               infotext=f"lake\nNegative prompt: cloud\nSeed: {seed}")
                else:
                    plan = dict(mode="auto")
                    if not legacy:
                        plan.update(sage=False, accelerated_bf16=False, dit="fp16",
                                    attention="FP16 SDPA", fallback="Sage requires 512x512")
                    job.update(precision=plan, cfg_batch=2, started_unix_ns=2,
                               model_open_s=.5, gpu_init_s=.1)
                jobs.append(job)
            if engine == "forge":
                bench.write(folder / "results.json", dict(
                    images=jobs, started_unix_ns=2, initialize_seconds=1, load_seconds=.5,
                    profile="default", attention={}, precision={}, flags=[], lora_s=None,
                    rng="CPU", models=[str(fake)] * 3, sigmas=self.grid))
            else:
                with (folder / "stdout.log").open("x", encoding="utf-8") as file:
                    for job in jobs:
                        file.write(json.dumps(job) + "\n")
            bench.write(folder / "launch.json", dict(argv=command))
            bench.write(folder / "process.json", dict(started_ns=1, returncode=0))
            bench.table(folder / "gpu.csv", [self.gpu])

        def isolate(forge, folder, count, profiling, solver, **kwargs):
            create(folder, "forge", count, ["worker", "--count", str(count), "--solver", solver])

        def native(folder, cmd, **kwargs):
            self.assertEqual(cmd[1], "generate" if save else "benchmark")
            create(folder, cmd[cmd.index("--backend") + 1], int(cmd[cmd.index("--batch-size") + 1]), cmd)

        inputs = dict(sigmas_sha256=hashlib.sha256(struct.pack("<3f", *self.grid)).hexdigest(),
                      noise_sha256={str(s): [str(s)] for s in range(1234, 1248)}, errors=[])
        with (patch.object(sys, "argv", argv), patch.object(bench, "gpu_sample", return_value=self.gpu),
              patch.object(bench, "isolate", isolate), patch.object(bench.shutil, "which", return_value="mock"),
              patch.object(bench, "monitor", native), patch.object(bench, "verify_inputs", return_value=inputs),
              patch("builtins.print")):
            bench.main()
        self.assertEqual((self.source / "summary.csv").exists(), not save)

    def check(self, expected):
        before = {p: p.stat().st_mtime_ns for p in self.source.rglob("*")}
        with patch("builtins.print"):
            self.assertEqual(audit.audit(self.source, self.out), expected)
        self.assertEqual(before, {p: p.stat().st_mtime_ns for p in self.source.rglob("*")})
        return audit.load(self.out / "report.json")

    def test_complete_capture_includes_all_warm_and_hot_images(self):
        self.capture()
        report = audit.load(self.source / "report.json")
        for route in report["native_routes"].values():
            self.assertIs(route["sage"], False)
            self.assertEqual(route["fallback"], "Sage requires 512x512")
        result = self.check(0)
        self.assertEqual(result["counts"], {"passed": 32})
        self.assertEqual(len(result["files"]), 48)
        self.assertTrue(all(f["recorded_png_sha256"] == f["png_sha256"] for f in result["files"]))
        with self.assertRaises(FileExistsError):
            audit.audit(self.source, self.out)

    def test_missing_historical_outputs_are_unavailable(self):
        self.capture(save=False, legacy=True)
        report = audit.load(self.source / "report.json")
        self.assertTrue(all(r["sage"] is None for r in report["native_routes"].values()))
        self.assertTrue(any("unverified" in caveat for caveat in report["caveats"]))
        # An unverified image copied into an old run must not supply a missing pair.
        Image.new("RGB", (16, 16)).save(self.source / "forge-3/first-0002.png")
        result = self.check(2)
        self.assertEqual(result["counts"], {"passed": 6, "unavailable": 26})
        self.assertEqual(sum(bool(f["recorded_rgb_sha256"]) for f in result["files"]), 22)
        self.assertFalse(any(f["recorded_png_sha256"] for f in result["files"]))

    def test_no_short_circuit_on_bad_rgb(self):
        self.capture(fail=True)
        result = self.check(1)
        bad = [(p["engine"], p["seed"]) for p in result["pairs"] if p["status"] == "failed"]
        self.assertEqual(bad, [("cuda", 1238), ("cuda", 1240)])
        self.assertEqual(result["compared"], 32)

    def test_changed_png_and_missing_file(self):
        self.capture()
        with (self.source / "cuda-3/first-0002.png").open("ab") as file:
            file.write(b"changed bytes, same pixels")
        (self.source / "vulkan-3/first-0004.png").unlink()
        result = self.check(1)
        self.assertEqual(result["counts"], {"passed": 30, "failed": 2})
        self.assertIn("PNG file hash changed", str(result["pairs"]))

    def test_changed_input_and_seed(self):
        self.capture()
        path = self.source / "cuda-1/launch.json"
        data = audit.load(path)
        data["argv"][data["argv"].index("--prompt") + 1] = "different"
        path.write_text(json.dumps(data), "utf-8")
        path = self.source / "forge-3/results.json"
        data = audit.load(path)
        data["images"][5]["noise_sha256"] = ["changed"]
        data["images"][7]["seed"] += 1
        path.write_text(json.dumps(data), "utf-8")
        result = self.check(1)
        self.assertEqual(result["counts"], {"passed": 27, "failed": 5})


if __name__ == "__main__":
    unittest.main()
