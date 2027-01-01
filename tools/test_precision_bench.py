"""CPU-only checks for paired benchmark accounting and read-only reuse."""
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision_bench as bench


class TimingTests(unittest.TestCase):
    def test_percentiles(self):
        stats = bench.statistics_row([3, 1, 2])
        self.assertEqual((stats["n"], stats["mean"], stats["median"]), (3, 2, 2))
        self.assertAlmostEqual(stats["stddev"], math.sqrt(2 / 3))
        self.assertAlmostEqual(stats["p90"], 2.8)
        self.assertAlmostEqual(stats["p95"], 2.9)
        self.assertEqual(bench.statistics_row([7])["stddev"], 0)
        for bad in ([], [-1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                bench.statistics_row(bad)

    def test_independent_cold_starts_and_disjoint_warmups(self):
        plans = list(bench.runs(dict(engines=list(bench.ENGINES), cold=3, warmup=3, hot=10)))
        self.assertEqual([engine for engine, _, _ in plans[::3]], list(bench.ENGINES))
        for backend in bench.ENGINES:
            self.assertEqual([n for engine, _, n in plans if engine == backend], [1, 1, 14])
        rows = [dict(engine="cuda", phase=f, inference_s=v)
                for f, v in (("cold", 9), ("warmup", 5), ("hot", 3), ("hot", 1))]
        self.assertEqual([x["mean"] for x in bench.summary(rows)], [9, 5, 2])

    def test_readonly_reuse_and_mismatch_detection(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            gpu = dict(name="Test", uuid="id", driver_version="v1")
            fake = root / "fake"
            fake.write_bytes(b"fixture")

            def isolate(forge, folder, count, *args, **kwargs):
                image = Image.new("RGB", (512, 512))
                image.putpixel((3, 4), (255, 255, 255))
                image.save(folder / "first.png")
                jobs = [dict(backend="forge", device_name="Test", seed=1234 + i,
                             rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                             png_s=.1 if i == 0 else None, text_s=.1, denoise_s=.5,
                             vae_s=.2, it_s=24, inference_s=1, peak_mib=3, steps_s=[.04] * 12)
                        for i in range(count)]
                bench.write(folder / "results.json", dict(
                    images=jobs, started_unix_ns=2, initialize_seconds=1, load_seconds=.5,
                    profile="default", attention={}, precision={}, flags=[], lora_s=None,
                    rng="CPU", models=[str(fake)] * 3))
                bench.write(folder / "process.json", dict(started_ns=1, returncode=0))
                bench.table(folder / "gpu.csv", [gpu])

            out = root / "results"
            argv = ["bench", "--out", str(out), "--engines", "forge", "--smoke",
                    "--forge", str(root / "install" / "private"), "--model", str(fake),
                    "--text-encoder", str(fake), "--vae", str(fake)]
            with (patch.object(sys, "argv", argv), patch.object(bench, "gpu_sample", return_value=gpu),
                  patch.object(bench, "isolate", isolate), patch.object(bench.shutil, "which", return_value="mock"),
                  patch("builtins.print")):
                bench.main()
                with self.assertRaises(ValueError):
                    bench.main()
            c = json.loads((out / "config.json").read_text("utf-8"))
            c.update(forge_results=str(out), engines=["forge", "cuda"])
            before = {p: p.stat().st_mtime_ns for p in out.rglob("*")}
            bench.verify_previous(c)
            self.assertEqual(before, {p: p.stat().st_mtime_ns for p in out.rglob("*")})
            for bad in (dict(cfg=5), dict(solver="euler-a"), dict(sha256={str(fake): "bad"}),
                        dict(gpu=dict(gpu, uuid="other")), dict(forge_precision="fp16")):
                with self.assertRaises(ValueError):
                    bench.verify_previous(dict(c, **bad))
            image = Image.new("RGB", (512, 512))
            image.putpixel((3, 4), (255, 0, 0))
            image.save(out / "forge-1" / "first.png")
            with self.assertRaises(ValueError):
                bench.verify_previous(c)


if __name__ == "__main__":
    unittest.main()
