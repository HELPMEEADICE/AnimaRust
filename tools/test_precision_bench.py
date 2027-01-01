"""CPU-only checks for paired benchmark accounting and read-only reuse."""
from argparse import Namespace
from collections import Counter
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
    def test_prepared_request_clock_and_cache_observation(self):
        import precision_bench_forge as worker

        p = Namespace(cached_c=[None, ["positive"]], cached_uc=[None, ["negative"]])
        image = Namespace(mode="RGB")
        result = Namespace(images=[image])

        def process(request):
            request.c = request.cached_c[1]
            request.uc = list(request.cached_uc[1])  # Equal content, new conditioning.
            return result

        with patch.object(worker.time, "perf_counter", side_effect=[1., 1.75]):
            self.assertEqual(worker.request_rgb(p, process), (result, .75, 1))
        image.mode = "RGBA"
        with self.assertRaisesRegex(ValueError, "RGB"):
            worker.request_rgb(p, process)

    def test_request_options_reject_uncertified_workloads(self):
        c = dict(engines=["forge", "cuda"], forge_precision="default", precision="auto",
                 dit_precision=None, text_precision=None, vae_precision=None, memory="auto",
                 width=512, height=512, serial_cfg=False, cfg=4, lora=[], attention="auto",
                 steps=12, solver="dpmpp-2m", shift=1, noise=None, rng="CPU", inputs="inputs",
                 forge_results=None, prompt="p", negative="n", smoke=False, save_images=False)
        bench.check_request_config(c)
        for key, value in dict(engines=["forge"], solver="euler", steps=20, width=768, cfg=3, shift=2,
                               attention="fp16", forge_precision="fp16", rng="NV", inputs=None,
                               smoke=True, save_images=True, negative="p", noise="noise.bin",
                               forge_results="old", lora=["a:1"]).items():
            with self.subTest(option=key), self.assertRaises(ValueError):
                bench.check_request_config(c | {key: value})

    def test_pin_new_fp16_launch_and_preserve_archived_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fake = root / "model"
            fake.write_bytes(b"test")
            common = dict(forge=root / "install/forge", out=root / "out", memory=None,
                          engines=None, forge_results=None, smoke=True, width=512, height=512,
                          cfg=4, shift=1, steps=12, prompt="lake", negative="rain", seed=7,
                          lora=[], serial_cfg=False, solver="dpmpp-2m", exe=fake,
                          inputs=None, noise=None, rng="CPU", model=fake, text_encoder=fake, vae=fake,
                          dit_precision=None, text_precision=None, vae_precision=None,
                          forge_precision="fp16", precision="auto")
            for attention in (None, "auto", "fp16", "reference"):
                cfg = bench.configure(Namespace(**common, attention=attention))
                expected = "reference" if attention == "reference" else "fp16"
                self.assertEqual(cfg["requested_attention"], attention)
                self.assertEqual(cfg["attention"], expected)
                for engine in ("cuda", "vulkan"):
                    command = bench.native_command(cfg, engine, 1, root)
                    self.assertEqual(command.count("--attention"), 1)
                    self.assertEqual(command[command.index("--attention") + 1], expected)
                old = dict(cfg, attention=attention)
                del old["requested_attention"]
                old_cmd = bench.native_command(old, "cuda", 1, root)
                self.assertEqual("--attention" in old_cmd, attention is not None)
                if attention:
                    self.assertEqual(old_cmd[old_cmd.index("--attention") + 1], attention)
            for change in (dict(precision="precise"), dict(dit_precision="precise"),
                           dict(forge_precision="default")):
                cfg = bench.configure(Namespace(**(common | change), attention="auto"))
                self.assertEqual(cfg["attention"], "auto")
            self.assertEqual(cfg["memory"], "auto")
            self.assertEqual(cfg["engines"], list(bench.ENGINES))

    def test_capability_query_only_for_sage(self):
        for enabled in (False, True):
            fields = bench.GPU_FIELDS + (",compute_cap" if enabled else "")
            samples = ["data"] * len(bench.GPU_FIELDS.split(","))
            if enabled:
                samples.append("8.9")
            with patch.object(bench.subprocess, "check_output", return_value=", ".join(samples)) as query:
                row = bench.gpu_sample(capability=enabled)
            self.assertIn("--query-gpu=" + fields, query.call_args.args[0])
            self.assertEqual(row.get("compute_cap"), "8.9" if enabled else None)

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

    def test_cfg_forward_counts_and_native_switch(self):
        settings = dict(exe="fixture", files=["a", "b", "c"], solver="euler", scheduler="uniform",
                        prompt="scene", negative="", seed=17, shift=1, width=16, height=16, steps=3,
                        precision="auto", memory="high", lora=[], rng="CPU", noise=None,
                        dit_precision=None, vae_precision=None, text_precision=None, attention=None)
        for serial, cfg, observed in [(False, 4, [2] * 3), (True, 4, [1] * 6), (False, 1, [1] * 3)]:
            c = dict(settings, serial_cfg=serial, cfg=cfg)
            cmd = bench.native_command(c, "cuda", 1, Path("."))
            self.assertEqual("--serial-cfg" in cmd, serial)
            bench.check_cfg(c, dict(backend="forge", cfg_batches=observed))
            bench.check_cfg(c, dict(backend="cuda", cfg_batch=observed[0]))
            with self.assertRaises(ValueError):
                bench.check_cfg(c, dict(backend="vulkan", seed=17, cfg_batch=3 - observed[0]))
            with self.assertRaises(ValueError):
                bench.check_cfg(c, dict(backend="forge", seed=17, cfg_batches=observed[:-1]))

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
                jobs = [dict(backend="forge", device_name="Test", seed=1234 + i, cfg_batches=[2] * 12,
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


class SageTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(mode="auto", sage=True, accelerated_bf16=True, dit="bf16", condition_rows=512,
                         source_text_weights=True, text="fp32-dense", residual="bf16",
                         sampler="fp32", quantized=False, resolution=[512, 512], fallback=None,
                         memory_accounting="Includes both persistent Lt workspaces.",
                         attention="SageAttention 2 SM89, per-thread INT8 QK, E4M3FN PV",
                         gemm="cuBLASLt BF16 x BF16 -> BF16, FP32 accumulation",
                         vae="BF16 tiled im2col and cuBLASLt, FP32 accumulation",
                         vae_attention="BF16 Tensor Core SDPA, FP32 online softmax")
        self.components = ("dit", "text", "vae")
        self.forge = dict(profile="default", sm=[8, 9], gpu="Test", flags=[],
                          attention=dict(dit="attention_sage", qwen="attention_pytorch",
                                         vae="pytorch_attention_vae"),
                          precision={k: {"torch.bfloat16": 20} for k in self.components},
                          packed_parameters={k: {} for k in self.components})

    def test_reject_unsupported_settings_before_launch(self):
        c = dict(engines=["forge", "cuda"], forge_precision="default", precision="auto",
                 dit_precision=None, text_precision="auto", vae_precision=None, memory="high",
                 width=512, height=512, serial_cfg=False, cfg=4, lora=[])
        bench.check_sage_config(c)
        for bad in (dict(engines=["vulkan"]), dict(forge_precision="fp16"), dict(precision="fast"),
                    dict(dit_precision="precise"), dict(text_precision="fast"), dict(vae_precision="fast"),
                    dict(memory="low"), dict(memory="auto"), dict(height=768), dict(width=1024),
                    dict(serial_cfg=True), dict(cfg=1), dict(lora=["fixture"])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.check_sage_config(dict(c, **bad))

    def test_reject_wrong_forge_path_or_weights(self):
        bench.check_sage_forge(self.forge)
        for bad in (dict(sm=[8, 6]), dict(profile="fp16"), dict(attention={}),
                    dict(attention=dict(self.forge["attention"], dit="attention_pytorch")),
                    dict(attention=dict(self.forge["attention"], vae="attention_sage")),
                    dict(packed_parameters=dict(self.forge["packed_parameters"], dit={"int8": 3}))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.check_sage_forge(dict(self.forge, **bad))
        for name in self.components:
            precision = dict(self.forge["precision"])
            precision[name] = {"torch.float16": 1, "torch.bfloat16": 19}
            with self.subTest(name=name), self.assertRaises(ValueError):
                bench.check_sage_forge(dict(self.forge, precision=precision))

    def test_reject_native_fallback_and_changed_memory(self):
        jobs = [dict(memory="High", seed=1234 + i) for i in range(14)]
        bench.check_sage_native(self.plan, jobs)
        for bad in (dict(sage=False), dict(dit="fp16"), dict(quantized=True), dict(vae="fp16"),
                    dict(source_text_weights=False), dict(vae_attention="fp32"),
                    dict(attention="SDPA"), dict(gemm="cuBLASLt FP16"),
                    dict(fallback="device lacks BF16"), dict(accelerated_bf16=False)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.check_sage_native(dict(self.plan, **bad), jobs)
        jobs[-1]["memory"] = "Low"
        with self.assertRaisesRegex(ValueError, "1247"):
            bench.check_sage_native(self.plan, jobs)

    def test_auto_mixed_backends_and_checked_forge_routes(self):
        c = dict(engines=["forge", "cuda", "vulkan"], precision="auto", memory="auto",
                 forge_precision="default", attention="auto", gpu=dict(compute_cap="8.9", name="Test"),
                 width=512, height=512, cfg=4, serial_cfg=False, lora=[], cold=1, forge_results=None,
                 dit_precision=None, text_precision=None, vae_precision=None)
        jobs = [dict(memory="High", seed=7)]
        fallback = dict(sage=False, accelerated_bf16=False, attention="FP16 cooperative",
                        dit="fp16", fallback="SM89 Sage unavailable on this backend or device")
        bench.check_native_route(c, "cuda", self.plan, jobs)
        bench.check_native_route(c, "vulkan", fallback, jobs)
        for bad in (dict(attention="reference"), dict(attention="fp16"), dict(forge_precision="fp16"),
                    dict(memory="normal"), dict(gpu=dict(compute_cap="7.5")), dict(precision="fast")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                bench.check_native_route(c | bad, "cuda", self.plan, jobs)
        for plan in (dict(self.plan, sage=False), dict(self.plan, sage=1),
                     dict(self.plan, condition_rows=513), dict(self.plan, fallback="FP16")):
            with self.assertRaises(ValueError):
                bench.check_native_route(c, "cuda", plan, jobs)
        with self.assertRaises(ValueError):
            bench.check_native_route(c, "vulkan", self.plan, jobs)
        with self.assertRaises(ValueError):
            bench.check_native_route(c, "cuda", self.plan, [dict(memory="Low", seed=7)])
        with self.assertRaises(ValueError):
            bench.check_native_route(c | dict(attention="fp16"), "vulkan", fallback, jobs)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = root / "forge-1/results.json"
            saved.parent.mkdir()
            processes = [dict(engine="cuda", precision=self.plan), dict(engine="vulkan", precision=fallback),
                         dict(engine="forge", precision=self.forge)]
            for invalid in (dict(sm=[8, 0]), dict(gpu="Other"), dict(attention={}), dict(precision={})):
                saved.write_text(json.dumps(self.forge | invalid), "utf-8")
                with self.assertRaises(ValueError):
                    bench.verified_routes(c, root, processes)
            saved.write_text(json.dumps(self.forge), "utf-8")
            selected = bench.verified_routes(c, root, processes)
            self.assertTrue(selected["cuda"]["sage"])
            self.assertFalse(selected["vulkan"]["sage"])
            self.assertEqual(selected["vulkan"]["fallback"], fallback["fallback"])
            saved.write_text(json.dumps({"sm": [7, 5]}), "utf-8")
            processes[0]["precision"] = fallback
            self.assertFalse(bench.verified_routes(c, root, processes)["cuda"]["sage"])

    def test_paired_sage_cold_hot_and_report(self):
        for choice in ("sage", "auto", None):
            with self.subTest(attention=choice):
                self.run_pair(choice)

    def test_prepared_request_pairing_and_failure_retention(self):
        self.plan["dit_blocks"] = 28
        self.forge["precision"]["dit"] = {"torch.bfloat16": 1_956_405_248}
        self.run_pair("auto", paired=True)

    def run_pair(self, choice, paired=False):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            fake = root / "fake"
            fake.write_bytes(b"fixture")
            gpu = dict(name="Test", uuid="id", driver_version="v1", compute_cap="8.9")
            image = Image.new("RGB", (512, 512))
            image.putpixel((3, 4), (255, 255, 255))
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            launches = []

            def records(folder, engine, count):
                image.save(folder / bench.image_name(engine, 0, count))
                launches.append(folder.name)
                bench.write(folder / "process.json", dict(started_ns=len(launches), process_s=0, warnings=[], returncode=0))
                bench.table(folder / "gpu.csv", [gpu])
                jobs = [dict(backend=engine, device_name="Test", seed=1234 + i,
                             png_s=.1 if i == 0 else None, text_s=.1, denoise_s=.5,
                             vae_s=.2, it_s=24, inference_s=1, peak_mib=3, steps_s=[.04] * 12)
                        for i in range(count)]
                if paired:
                    (folder / "rgb").mkdir()
                    for i, job in enumerate(jobs):
                        job.update(condition_cache_hits=2 if i else 0, request_rgb_s=.95 if engine == "forge" else .9)
                        (folder / "rgb" / f"{i}.rgb").write_bytes(image.tobytes())
                return jobs

            def isolate(forge, folder, count, *args, **kwargs):
                jobs = records(folder, "forge", count)
                for job in jobs:
                    job.update(cfg_batches=[2] * 12, rgb_sha256=digest,
                               infotext=f"{bench.PROMPT}\nNegative prompt: {bench.NEGATIVE}\n")
                if paired:
                    command = bench.worker_command(forge, folder, count, *args,
                                                   worker_script=kwargs["worker_script"],
                                                   extra_args=kwargs["extra_args"])
                    bench.write(folder / "launch.json", dict(argv=command))
                bench.write(folder / "results.json", dict(
                    self.forge, images=jobs, started_unix_ns=10, initialize_seconds=1,
                    function="sample_dpmpp_2m", persistent_cond_cache=True, webui_argv=["webui.py"],
                    load_seconds=.5, lora_s=None, rng="CPU", models=[str(fake)] * 3))

            def monitor(folder, command, **kwargs):
                self.assertEqual(command[1], "benchmark")
                self.assertEqual("--attention" in command, choice is not None)
                self.assertEqual("--benchmark-rgb-dir" in command, paired)
                if paired:
                    self.assertEqual(command[command.index("--benchmark-rgb-dir") + 1], str(folder / "rgb"))
                    bench.write(folder / "launch.json", dict(argv=command))
                if choice:
                    self.assertEqual(command[command.index("--attention") + 1], choice)
                memory = "high" if choice == "sage" else "auto"
                for flag, value in dict(memory=memory, precision="auto", backend="cuda").items():
                    self.assertEqual(command[command.index("--" + flag) + 1], value)
                jobs = records(folder, "cuda", int(command[command.index("--batch-size") + 1]))
                for job in jobs:
                    job.update(precision=self.plan, memory="High", cfg_batch=2,
                               started_unix_ns=10, model_open_s=.5, gpu_init_s=.1)
                (folder / "stdout.log").write_text("\n".join(map(json.dumps, jobs)), encoding="utf-8")

            out = root / "results"
            argv = ["bench", "--out", str(out), "--exe", str(fake),
                    "--forge", str(root / "install" / "private"), "--model", str(fake),
                    "--text-encoder", str(fake), "--vae", str(fake), "--inputs", str(fake)]
            if choice:
                argv.extend(["--attention", choice])
            if paired:
                argv.append("--paired-requests")
            elif choice != "sage":
                argv.extend(["--engines", "forge", "cuda"])
            inputs = dict(errors=[], noise_sha256={i: ["sha"] for i in range(1234, 1248)})
            with (patch.object(sys, "argv", argv), patch.object(bench, "gpu_sample", return_value=gpu),
                  patch.object(bench, "monitor", monitor), patch.object(bench, "isolate", isolate),
                  patch.object(bench.shutil, "which", return_value="mock"),
                  patch.object(bench, "verify_inputs", return_value=inputs), patch("builtins.print")):
                if choice == "sage" or paired:
                    with patch.dict(gpu, compute_cap="7.5"), self.assertRaisesRegex(ValueError, "SM89"):
                        bench.main()
                self.assertFalse(out.exists())
                bench.main()
            report = json.loads((out / "report.json").read_text("utf-8"))
            self.assertFalse(report["strict_comparison"])
            self.assertEqual(report["config"]["engines"], ["forge", "cuda"])
            self.assertEqual(report["config"]["requested_attention"], choice)
            self.assertTrue(report["native_routes"]["cuda"]["sage"])
            self.assertEqual(report["config"]["gpu"]["compute_cap"], "8.9")
            self.assertTrue(any("SageAttention" in line for line in report["caveats"]))
            self.assertTrue(any(self.plan["memory_accounting"] in line for line in report["caveats"]))
            self.assertEqual(len(report["first_rgb"]), 3)
            self.assertEqual(len(report["processes"]), 6)
            self.assertEqual("paired_requests" in report, paired)
            self.assertEqual((out / "paired-requests.csv").exists(), paired)
            if paired:
                result = report["paired_requests"]
                self.assertEqual(result, json.loads((out / "paired-requests.json").read_bytes()))
                self.assertTrue(result["eligible"])
                self.assertFalse(result["strict_comparison"])
                self.assertEqual(len(result["commands"]), 6)
                self.assertEqual(len(result["pairs"]), 16)
                self.assertTrue(all(r["rgb_passed"] and r["rgb_exact"] for r in result["pairs"]))
                self.assertEqual(result["hot"]["cuda"]["n"], 10)
                self.assertEqual(result["hot"]["forge"]["median"], .95)
                self.assertAlmostEqual(result["cuda_over_forge_median"], .9 / .95)
                self.assertTrue(all(r["inference_s"] == 1 for r in report["images"]))
                self.reject_bad_pairs(out, report)
            for engine in ("forge", "cuda"):
                phases = Counter(r["phase"] for r in report["images"] if r["engine"] == engine)
                self.assertEqual(phases, dict(cold=3, warmup=3, hot=10))
                hot = [s for s in report["stats"] if s["engine"] == engine and s["phase"] == "hot"
                       and s["metric"] == "inference_s"]
                self.assertEqual([s["n"] for s in hot], [10])

    def reject_bad_pairs(self, out, report):
        data = out / "cuda-3/results.json"
        jobs = json.loads(data.read_bytes())
        jobs[5]["condition_cache_hits"] = 1
        jobs[6]["request_rgb_s"] = 2
        data.write_text(json.dumps(jobs), encoding="utf-8")
        (out / "cuda-3/launch.json").write_text('{"argv":[]}', encoding="utf-8")
        (out / "cuda-3/rgb/7.rgb").write_bytes(b"short")
        (out / "cuda-3/rgb/8.rgb").write_bytes(b"\xff" * (512*512*3))
        report["inputs"]["errors"] = ["wrong grid"]
        result = bench.request_report(report["config"], out, report["processes"],
                                      report["first_rgb"], report["inputs"])
        self.assertFalse(result["eligible"])
        self.assertNotIn("hot", result)
        self.assertNotIn("cuda_over_forge_median", result)
        self.assertEqual(len(result["pairs"]), 16)
        self.assertEqual([p["index"] for p in result["pairs"] if p["errors"]], [5, 6, 7, 8])
        self.assertTrue(any("command" in e for e in result["errors"]))
        self.assertTrue(any("RNG" in e for e in result["errors"]))
        self.assertFalse(result["pairs"][10]["rgb_passed"])


if __name__ == "__main__":
    unittest.main()
