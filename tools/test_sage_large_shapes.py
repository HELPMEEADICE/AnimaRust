"""CPU-only tests for the extended SM89 fixed-input probe."""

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
import sage_large_shapes as large
from sage_large_shapes import check, probe


class Inputs(unittest.TestCase):
    def test_shapes_and_distinct_rows(self):
        self.assertEqual(large.CASES, [(2304, 2304), (2304, 512), (3952, 3952),
                                       (3952, 512), (4096, 4096), (4096, 512)])
        full = large.indices(4096)
        self.assertEqual(full.shape, (2, 16, 4096))
        for row in full.reshape(32, 4096):
            self.assertTrue(np.all((row >= 0) & (row < 16384)))
            self.assertEqual(np.unique(row).size, 4096)
        np.testing.assert_array_equal(full[:, :, :3952], large.indices(3952))
        specs = probe.specs(2, 3952, 3952)
        self.assertEqual(specs["v_fp8"][1], [2, 16, 128, 3968])
        self.assertEqual(specs["q_scale"][1], [2, 16, 992])
        self.assertEqual(specs["k_scale"][1], [2, 16, 248])
        self.assertEqual(specs["out"][1], [2, 16, 3952, 128])

    def test_gather_uses_matching_vectors_and_preserves_cross_keys(self):
        first = np.arange(32768, dtype="<u2").reshape(2, 16, 1024, 1)
        x = np.broadcast_to(first, (2, 16, 1024, 128))
        source = {"self": dict(q=x, k=x, v=x), "cross": dict(q=x, k=x[:, :, :512], v=x[:, :, :512])}
        rows = large.inputs(source, 2304, 2304)
        expected = large.indices(2304) + np.arange(2)[:, None, None] * 16384
        for name in "qkv":
            self.assertEqual(rows[name].dtype, np.dtype("<u2"))
            np.testing.assert_array_equal(rows[name][..., 127], expected)
        other = large.inputs(source, 2304, 512)
        np.testing.assert_array_equal(rows["q"], other["q"])
        for key in "kv":
            self.assertIs(other[key], source["cross"][key])
        with self.assertRaises(ValueError):
            large.inputs(source, 2304, 511)


class Integrity(unittest.TestCase):
    def test_reference_checks_input_and_stride_even_if_rehashed(self):
        # Use tiny dimensions for the file-level verifier in isolation.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sel = dict(kind="self", queries=16, keys=16, case="2x16x16", cfg=[1, 0], input_sha256={})
            path = root / sel["case"] / "self"
            path.mkdir(parents=True)
            tensors = {}
            for name, (dtype, shape) in probe.specs(2, 16, 16).items():
                data = np.zeros(shape, probe.DTYPES[dtype]).tobytes()
                (path / (name + ".bin")).write_bytes(data)
                digest = hashlib.sha256(data).hexdigest()
                tensors[name] = dict(dtype=dtype, shape=shape, bytes=len(data), sha256=digest,
                                     source_stride=check.stride(name, shape))
                if name in ("q", "k", "v"):
                    sel["input_sha256"][name] = digest
            info = dict(version="test", sources={}, kernel=probe.KERNEL, kernel_args=[],
                        storage="test", v_quant_args=[], traces={"self": dict(path="self")})
            ops = {probe.V_PACK: [1], probe.V_QUANT: [16, 2.25, 1], probe.KERNEL: [1, 0, 3, 128**-.5, 0]}
            trace = dict(path="self", cfg=[1, 0], layout="HND", causal=False, masked=False,
                         ops=ops, tensors=tensors)
            checks = {key: dict(elements=65536, differing=0)
                      for key in ("direct_vs_tapped", "tapped_vs_fused")}
            manifest = dict(info, fixed_input=True, source_path="self", source_manifest_sha256="source",
                            selection=sel, traces={"self": trace}, checks=checks, passed=True)

            def verify():
                raw = json.dumps(manifest).encode()
                (path.parent / "manifest.json").write_bytes(raw)
                result = dict(manifest_sha256=hashlib.sha256(raw).hexdigest(), checks=checks, passed=True)
                large.verify_case(root, dict(sel, result=result), sel, info, "source")

            verify()
            tensors["k_smooth"]["source_stride"][1] = 16 * 128
            with self.assertRaisesRegex(ValueError, "stride"):
                verify()
            tensors["k_smooth"]["source_stride"][1] = 128
            k = path / "k.bin"
            raw = b"\x01" + k.read_bytes()[1:]
            k.write_bytes(raw)
            tensors["k"]["sha256"] = hashlib.sha256(raw).hexdigest()
            with self.assertRaisesRegex(ValueError, "rearrangement"):
                verify()

    def test_serial_probe_checks_every_node_and_keeps_failures(self):
        cases = {f"2x{m}x{k}": dict(case=f"2x{m}x{k}", kind="self" if m == k else "cross",
                                    batch=2, queries=m, keys=k) for m, k in large.CASES}
        fail = False

        def mock_probe(command, stdout, **kwargs):
            name = Path(command[1]).name
            case = cases[name]
            b, m, k = check.dimensions(case)
            lines = ["device=test", f"{case['kind']} Q={m} K={k} batch={b}"]
            for node in check.NODES:
                if fail and name == "2x4096x512" and node == "out":
                    continue
                bad = int(fail and name == "2x3952x3952" and node == "k_mean")
                lines.append(f"{node} mismatches={bad}/{prod(probe.specs(b, m, k)[node][1])}")
            stdout.write(("\n".join(lines) + "\n").encode())
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as tmp, patch.object(subprocess, "run", mock_probe):
            root = Path(tmp)
            source = root / "report.json"
            source.write_text("{}", encoding="utf8")
            meta = dict(gpu="test", cases=list(cases.values()), report_sha256=large.bench.sha256(source))
            with patch("builtins.print"):
                self.assertTrue(large.run(root, root / "ok", Path(__file__), meta))
                fail = True
                self.assertFalse(large.run(root, root / "fail", Path(__file__), meta))
                with self.assertRaises(FileExistsError):
                    large.run(root, root / "fail", Path(__file__), meta)
            with (root / "fail/checks.csv").open(encoding="utf8", newline="") as f:
                rows = {(r["case"], r["node"]): r for r in csv.DictReader(f)}
            self.assertEqual(len(rows), 54)
            self.assertEqual(rows["2x3952x3952", "k_mean"]["mismatches"], "1")
            self.assertEqual(rows["2x4096x512", "out"]["case_passed"], "False")
            self.assertEqual(rows["2x4096x512", "out"]["elements"], "")


if __name__ == "__main__":
    unittest.main()
