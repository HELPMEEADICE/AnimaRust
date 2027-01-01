"""Synthetic CPU-only checks for the cuBLASLt log reader."""
from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_sage_lt as lt


def case(name="self.q", index=0, ms=1.0, errors=0, **overrides):
    row = dict(case=name, dtype="bf16", m=4, n=12 if name == "self.qkv" else 4, k=8,
               id=7, tile=1, split=0, reduction=0, workspace=0, index=index,
               mismatches=errors, event_ms=[ms] * 50)
    row.update(overrides)
    row.setdefault("elements", row["m"] * row["n"])
    return row


class CompareLt(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "trials.jsonl"
        self.out = self.path.parent / "result"

    def load(self, *rows):
        self.path.write_bytes(b"".join(json.dumps(row).encode() + b"\r\n" for row in rows))
        return lt.summarize(self.path)

    def test_only_exact_outputs_and_median_not_mean(self):
        report = self.load(case(index=2, ms=0.01, errors=1), case(ms=4.0),
                           case(index=3, ms=2.0),
                           case(index=1, id=101, split=2, workspace=65536, event_ms=[2.0] * 49 + [500.0]))
        row, = report["summary"]
        self.assertEqual((row["tested"], row["eligible"], row["rejected"]), (4, 3, 1))
        self.assertEqual((row["best_index"], row["best_median_ms"], row["best_workspace"]), (1, 2., 65536))
        self.assertEqual((row["speedup"], row["saved_ms"]), (2., 2.))
        self.assertEqual((row["best_id"], row["best_split"], row["default_id"]), (101, 2, 7))
        bad, _, _, best = report["algorithms"]
        self.assertFalse(bad["exact"])
        self.assertEqual(best["samples"], 50)
        self.assertEqual(best["n"], 4)
        self.assertGreater(best["mean_ms"], 4.)
        self.assertEqual(best["p95_ms"], 2.)
        self.assertEqual(best["max_ms"], 500.)
        self.assertEqual(report["sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_missing_or_inexact_defaults_are_not_speed_baselines(self):
        for trials, expected, index in [
            ([case(index=4)], "missing_default", 4),
            ([case(errors=1), case(index=2)], "inexact_default", 2),
            ([case(errors=16)], "no_exact_algorithm", None),
        ]:
            with self.subTest(expected=expected):
                row, = self.load(*trials)["summary"]
                self.assertIn(expected, row["status"])
                self.assertEqual(row["best_index"], index)
                self.assertIsNone(row["speedup"])
                self.assertIsNone(row["saved_ms"])

    def test_estimated_qkv_uses_compatible_width_dtype_m_and_k(self):
        trials = [case("self." + k, ms=t) for k, t in zip(("q", "k", "v", "qkv"), (3., 4., 5., 8.))]
        trials += [case("self.qkv", 1, 1., errors=1), case("self.qkv", 2, 4.),
                   case("self.v", 1, 2., workspace=1024)]
        for extra in (dict(dtype="fp16"), dict(m=8), dict(k=16), dict(n=14)):
            trials.append(case("self.qkv", ms=0.01, **extra))
        rows = self.load(*trials)["qkv"]
        default, best = [r for r in rows if r["status"] == "ok"]
        self.assertEqual((default["choice"], default["sum_medians_ms"], default["speedup"]),
                         ("default", 12., 1.5))
        self.assertEqual((best["choice"], best["sum_medians_ms"], best["speedup"]), ("best", 9., 2.25))
        self.assertEqual((best["qkv_index"], best["v_index"], best["v_workspace"]), (2, 1, 1024))
        failed = [r for r in rows if r["status"] != "ok"]
        self.assertEqual(len(failed), 8)
        self.assertTrue(all(r["speedup"] is None and "missing_q" in r["status"] for r in failed))

    def test_inexact_qkv_never_promoted(self):
        rows = self.load(case("self.q"), case("self.k"), case("self.v"),
                         case("self.qkv", errors=1))["qkv"]
        self.assertEqual([r["status"] for r in rows], ["inexact_qkv", "no_best_qkv"])
        self.assertTrue(all(r["speedup"] is None for r in rows))

    def test_malformed_samples_duplicates_and_bad_dimensions(self):
        for bad in (case(event_ms=[1.] * 49), case(event_ms=[1.] * 51), case(ms=-1.), case(ms=0.),
                    case(ms=float("nan")), case(ms=float("inf")), case(ms=True), case(errors=17),
                    case(errors=-1), case(elements=0), case(m=0), case(n=1.5), case(k=False),
                    case(index=-1), case(workspace=-1), case(dtype=""), case(id=None), [], case()):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "trials.jsonl:2:"):
                self.load(case(), bad)
        with self.assertRaisesRegex(ValueError, "empty input"):
            self.load()
        self.path.write_bytes(b"not JSON\n")
        with self.assertRaisesRegex(ValueError, "trials.jsonl:1:"):
            lt.summarize(self.path)

    def test_cli_keeps_all_algorithms_and_never_overwrites(self):
        data = self.load(case(), case(index=1, errors=1), case("self.qkv"))
        argv = [str(self.path), "--out", str(self.out)]
        with redirect_stdout(io.StringIO()):
            lt.main(argv)
        self.assertEqual(json.loads((self.out / "report.json").read_bytes()), data)
        for name in ("algorithms", "summary", "qkv"):
            with (self.out / f"{name}.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), len(data[name]))
            if name == "algorithms":
                self.assertEqual(rows[1]["mismatches"], "1")
                self.assertEqual(rows[1]["exact"], "False")
        before = {p: p.read_bytes() for p in self.out.iterdir()}
        self.load(case("mlp"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            lt.main(argv)
        self.assertEqual(before, {p: p.read_bytes() for p in self.out.iterdir()})


if __name__ == "__main__":
    unittest.main()
