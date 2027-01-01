"""CPU fixtures only. Never start the benchmark worker or probe a device."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision_sweep as sweep


class Sweep(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "batch"
        self.argv = ["--forge", str(self.root / "install" / "forge"), "--out", str(self.out)]

    def parse(self, *args):
        return sweep.parse([*self.argv, *args])

    def events(self):
        return [json.loads(line) for line in (self.out / "status.jsonl").read_bytes().splitlines()]

    def test_coverage_stable_ranks_and_filters(self):
        _, jobs = self.parse()
        expected = set(itertools.product(
            ["512x512", "768x768", "1024x1024", "832x1216", "1216x832"],
            [12, 20, 28], ["euler", "euler-a", "dpmpp-2m"]))
        self.assertEqual(len(jobs), 45)
        self.assertEqual(len({j["case"] for j in jobs}), 45)
        self.assertEqual({(f"{j['width']}x{j['height']}", j["steps"], j["solver"]) for j in jobs}, expected)
        self.assertEqual([j["scheduler"] for j in jobs[:3]], ["normal", "uniform", "simple"])
        self.assertEqual(self.parse("--core")[1], jobs[:7])
        _, filtered = self.parse("--sizes", "1216x832", "832x1216", "--steps", "20",
                                 "--solvers", "euler-a", "--ranks", "6", "5", "5")
        self.assertEqual(filtered, jobs[4:6])
        work = [job["width"] * job["height"] * job["steps"] for job in jobs[7:]]
        self.assertEqual(work, sorted(work))

    def test_plan_only_no_worker_no_overwrite(self):
        with patch.object(subprocess, "run") as worker, redirect_stdout(io.StringIO()):
            self.assertEqual(sweep.run(*self.parse("--plan-only")), 0)
            worker.assert_not_called()
        plan = json.loads((self.out / "plan.json").read_bytes())
        self.assertEqual(len(plan["cases"]), 45)
        self.assertEqual([item["status"] for item in self.events()], ["planned"] * 45)
        self.assertEqual(len({c["argv"][c["argv"].index("--out") + 1] for c in plan["cases"]}), 45)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.parse("--plan-only")

    def test_safe_forwarding_and_reuse(self):
        old = self.root / "existing"
        old.mkdir()
        extra = ["--serial-cfg", "--prompt", "a (red:1.2) cabin", "--lora", "A:0.7", "--lora", "B:-0.4"]
        args, jobs = self.parse("--forge-results", str(old), "--engines", "vulkan", "--ranks", "5",
                                "--smoke", "--", *extra)
        cmd = sweep.command(args, jobs[0])
        self.assertEqual(cmd[1:3], ["-I", "-B"])
        self.assertEqual(cmd[-len(extra):], extra)
        self.assertIn("--smoke", cmd)
        self.assertEqual(Path(cmd[cmd.index("--forge-results") + 1]), old / jobs[0]["case"])
        sweep.write(old / "report.json", {})
        cmd = sweep.command(args, jobs[0])
        self.assertEqual(Path(cmd[cmd.index("--forge-results") + 1]), old)
        for wrong in (["--forge-results", str(old)], ["--forge-results", str(old), "--engines", "forge"],
                      ["--core", "--ranks", "8"], ["--out", str(self.root / "install" / "results")],
                      ["--", "--out=override"], ["--", "--wi", "512"], ["--", "--noise", "noise.bin"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.parse(*wrong)

    def test_serial_execution_and_preservation_of_failures(self):
        args, jobs = self.parse("--ranks", "1", "2", "3", "--smoke")
        calls = []

        def fixture(cmd, stdout, stderr):
            job = jobs[len(calls)]
            calls.append(job["rank"])
            self.assertEqual(cmd, sweep.command(args, job))
            stdout.write(b"fixture output\n")
            self.assertEqual(stderr, subprocess.STDOUT)
            if job["rank"] == 1:
                return subprocess.CompletedProcess(cmd, 2)
            folder = self.out / job["case"]
            folder.mkdir()
            errors = ["low SSIM"] if job["rank"] == 2 else []
            stats = dict(engine="cuda", phase="hot", metric="inference_s", n=1,
                         mean=1, median=1, p90=1, p95=1, stddev=0, min=1, max=1)
            report = dict(config=dict(job, engines=["forge", "cuda"], forge_precision="fp16",
                                      precision="auto"), stats=[stats],
                          first_rgb=[dict(engine="cuda", launch=1, errors=errors)], inputs={"errors": []},
                          strict_comparison=False)
            sweep.write(folder / "report.json", report)
            return subprocess.CompletedProcess(cmd, int(bool(errors)))

        with patch.object(subprocess, "run", fixture), redirect_stdout(io.StringIO()):
            self.assertEqual(sweep.run(args, jobs), 1)
        self.assertEqual(calls, [1, 2, 3])
        self.assertEqual([e["status"] for e in self.events()[3:]],
                         ["running", "failed", "running", "failed", "running", "smoke"])
        self.assertIn("cuda-1: low SSIM", self.events()[-3]["errors"])
        with (self.out / "summary.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row["status"] for row in rows], ["failed", "failed", "smoke"])
        self.assertEqual([row["median"] for row in rows], ["", "1", "1"])
        self.assertEqual(len(list(self.out.glob("*.log"))), 3)
        with self.assertRaisesRegex(ValueError, "solver"):
            sweep.read_report(self.out / jobs[1]["case"] / "report.json", jobs[0])
        old = json.loads((self.out / jobs[2]["case"] / "report.json").read_bytes())
        del old["inputs"]
        sweep.write(self.root / "old.json", old)
        stats, info = sweep.read_report(self.root / "old.json", jobs[2])
        self.assertEqual(stats, old["stats"])
        self.assertTrue(info["errors"])

    def test_interrupt_records_partial_run(self):
        with patch.object(subprocess, "run", side_effect=KeyboardInterrupt), redirect_stdout(io.StringIO()):
            self.assertEqual(sweep.run(*self.parse("--core")), 130)
        self.assertEqual(self.events()[-1]["status"], "interrupted")
        self.assertEqual(len(list(self.out.glob("*.log"))), 1)


if __name__ == "__main__":
    unittest.main()
