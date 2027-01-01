"""CPU tests for the fixed-input matrix verifier. No Forge capture or GPU required."""

import csv
import hashlib
import json
from math import prod
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_sage_shapes as check
import probe_sage as probe
import sage_shapes as shapes


GPU = "test device"


def case(b, m, k):
    kind = "self" if m == k else "cross"
    return dict(batch=b, queries=m, keys=k, case=f"{b}x{m}x{k}",
                kind=kind, source=kind if k <= 512 else "self")


def log(row):
    b, m, k = check.dimensions(row)
    lines = [f"device={GPU}", f"{row['kind']} Q={m} K={k} batch={b}"]
    specs = probe.specs(b, m, k)
    lines.extend(f"{node} mismatches=0/{prod(specs[node][1])}" for node in check.NODES)
    return "\n".join(lines) + "\n"


class MatrixTests(unittest.TestCase):
    def test_exact_matrix(self):
        rows = [case(*dims) for dims in shapes.DEFAULT]
        names = [row["case"] for row in rows]
        check.matrix(rows[::-1], names)
        for bad in (rows[:-1], rows + rows[:1], rows[:-1] + rows[:1],
                    rows[:-1] + [case(1, 256, 256)]):
            with self.assertRaises(ValueError):
                check.matrix(bad, names)
        with self.assertRaises(ValueError):
            check.matrix(rows, names[:-1])

    def test_padded_counts(self):
        row = case(2, 1024, 687)
        counts = check.parse_log(log(row), row, GPU)
        self.assertEqual(len(counts), 9)
        self.assertEqual(counts["v_fp8"]["elements"], 2883584)
        self.assertEqual(counts["k_int8"]["elements"], 2813952)
        self.assertEqual(counts["k_scale"]["elements"], 1408)
        row = case(1, 16, 64)
        counts = check.parse_log(log(row), row, GPU)
        self.assertEqual(counts["q_scale"]["elements"], 512)
        self.assertEqual(counts["out"]["elements"], 32768)

    def test_bad_probe_logs(self):
        row = case(1, 1008, 1008)
        good = log(row)
        for bad in (good.replace(GPU, "other"), good.replace("self", "cross"),
                    good.replace("batch=1", "batch=2"), good.replace("Q=1008", "Q=1024"),
                    good.replace("k_mean", "k_smooth"), good.replace("v_scale", "other"),
                    good.replace("=0/2048", "=1/2048"), good.replace("=0/2048", "=0/0"),
                    good.rsplit("out ", 1)[0], good + "out mismatches=0/2064384\n"):
            with self.subTest(text=bad), self.assertRaises(ValueError):
                check.parse_log(bad, row, GPU)

    def test_duplicate_json_fields(self):
        with self.assertRaises(ValueError):
            json.loads('{"passed": false, "passed": true}', object_pairs_hook=check.unique)
        with self.assertRaises(ValueError):
            check.exact("count", False, 0)

    def test_serial_runner_preserves_failure_and_history(self):
        rows = [case(*dims) for dims in shapes.DEFAULT]
        index = {row["case"]: row for row in rows}
        expected_failure = rows[2]["case"]

        def mock_probe(command, stdout, **kwargs):
            name = Path(command[1]).name
            stdout.write(log(index[name]).encode())
            return subprocess.CompletedProcess(command, 1 if name == expected_failure else 0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, "run", mock_probe):
            root = Path(tmp)
            out = root / "new"
            source = root / "report.json"
            source.write_text("{}", encoding="utf8")
            meta = dict(gpu=GPU, cases=rows, report_sha256=check.bench.sha256(source))
            with patch("builtins.print"):
                self.assertFalse(check.run(root, out, Path(__file__), meta))
            report = json.loads((out / "report.json").read_bytes())
            self.assertFalse(report["passed"])
            self.assertEqual([r["case"] for r in report["cases"] if not r["passed"]], [expected_failure])
            self.assertEqual(len(list(out.glob("*.log"))), 62)
            with (out / "checks.csv").open(encoding="utf8", newline="") as f:
                self.assertEqual(len(list(csv.DictReader(f))), 62 * 9)
            with self.assertRaises(FileExistsError):
                check.run(root, out, Path(__file__), meta)


class ReferenceTests(unittest.TestCase):
    """A small synthetic capture exercises the same file and metadata checks."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        path = self.root / "1x16x64"
        self.folder = path / "cross"
        self.folder.mkdir(parents=True)
        self.manifest = path / "manifest.json"
        specs = probe.specs(1, 16, 64)
        self.tensors = {}
        for name, (dtype, shape) in specs.items():
            data = np.zeros(shape, probe.DTYPES[dtype]).tobytes()
            (self.folder / (name + ".bin")).write_bytes(data)
            self.tensors[name] = dict(dtype=dtype, shape=shape, source_stride=check.stride(name, shape),
                                      bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        original = {key: np.zeros((2, 16, rows, 128), "<u2")
                    for key, rows in zip("qkv", (32, 64, 64))}
        self.orig = {"cross": original}
        source = dict(cfg=[1, 0], path="dit.blocks.0.cross_attn", tensors={
            key: dict(dtype="bfloat16", shape=list(x.shape), sha256=hashlib.sha256(x.tobytes()).hexdigest())
            for key, x in original.items()})
        ref = self.reference = dict(version="test", sources={}, storage="little-endian", kernel=probe.KERNEL,
                                    kernel_args=[], v_quant_args=[], traces={"cross": source})
        self.selection = shapes.plan(ref, (1, 16, 64))
        checks = {key: dict(elements=32768, differing=0)
                  for key in ("direct_vs_tapped", "tapped_vs_fused")}
        ops = {probe.V_PACK: [1], probe.V_QUANT: [64, 2.25, 1], probe.KERNEL: [1, 0, 3, 128**-.5, 0]}
        trace = dict(path=source["path"], cfg=[0], layout="HND", causal=False, masked=False,
                     ops=ops, tensors=self.tensors)
        self.data = dict(ref, source_path=source["path"], source_manifest_sha256="source",
                         fixed_input=True, selection=self.selection, traces={"cross": trace},
                         checks=checks, passed=True)

    def verify(self, digest=None):
        raw = json.dumps(self.data).encode()
        self.manifest.write_bytes(raw)
        result = dict(manifest_sha256=digest or hashlib.sha256(raw).hexdigest(),
                      checks=self.data["checks"], passed=True)
        row = dict(self.selection, result=result)
        return check.verify_case(self.root, row, self.reference, "source", self.orig)

    def test_valid_reference_and_manifest_hash(self):
        self.assertEqual(self.verify()["case"], "1x16x64")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.verify("0" * 64)

    def test_metadata(self):
        self.tensors["k_smooth"]["source_stride"][1] = 1
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.verify()
        self.tensors.pop("k_mean")
        with self.assertRaisesRegex(ValueError, "13 tensor"):
            self.verify()

    def test_rehashed_reference_check_and_kernel(self):
        self.data["checks"]["direct_vs_tapped"]["differing"] = 1
        with self.assertRaises(ValueError):
            self.verify()
        self.data["checks"]["direct_vs_tapped"]["differing"] = 0
        self.data["traces"]["cross"]["ops"][probe.V_QUANT][1] = 448
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.verify()

    def test_corruption_and_non_finite(self):
        path = self.folder / "v_fp8.bin"
        raw = b"\x7f" + path.read_bytes()[1:]
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.verify()
        self.tensors["v_fp8"]["sha256"] = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.verify()

    def test_rehashed_wrong_slice(self):
        path = self.folder / "q.bin"
        raw = b"\x01" + path.read_bytes()[1:]
        path.write_bytes(raw)
        self.tensors["q"]["sha256"] = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, "source slice"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
