"""CPU tests for input integrity, stable variant IDs and complete capture reporting."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_mixed_softmax as probe


class MixedSoftmax(unittest.TestCase):
    def test_all_orders_and_stable_replay_indices(self):
        variants = probe.configs()
        self.assertEqual(variants.shape, (1936, 5))
        self.assertEqual(len(set(map(tuple, variants))), 1936)
        self.assertEqual(tuple(variants[0]), (4, 0, 0, 0, 0))
        self.assertEqual(tuple(variants[5]), (8, 0, 0, 0, 7))
        self.assertEqual(probe.DIVISION[0], "frcp_rn_mul")
        self.assertEqual(probe.DIVISION[2], "rcp_approx_mul")
        self.assertEqual({8 * row[0] for row in variants}, {8, 16, 32, 64})
        self.assertTrue(all(g == 8 for g, _, _, _, carry in variants if carry in (4, 7)))

    def test_instrumented_copy_preserves_unmodified_kernel(self):
        source = probe.source().decode()
        self.assertIn((probe.CUDA / "mixed.cu").read_text(encoding="utf-8"), source)
        self.assertEqual(source.count("void capture_attention("), 1)
        self.assertIn("capture_attention<128,64>", source)
        self.assertIn("void evaluate(", source)

    def test_fixed_file_size_digest_and_half_values(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(probe, "SIZE", 128):
            path = Path(temp) / "example.bin"
            values = np.arange(128, dtype="<f4")
            values.tofile(path)
            checksum = probe.digest(values)
            np.testing.assert_array_equal(probe.read_tensor(path, checksum), values)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                probe.read_tensor(path, "0" * 64)
            path.write_bytes(values.tobytes() + b"x")
            with self.assertRaisesRegex(ValueError, "bytes"):
                probe.read_tensor(path, checksum)
            for bad in (float("nan"), float("inf"), 1.0001, 65536.0):
                values[0] = bad
                values.tofile(path)
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    probe.read_tensor(path, probe.digest(values))

    def test_bitwise_rows_count_signed_zeros(self):
        expected = np.zeros(256, dtype="<f4")
        actual = expected.copy()
        actual[0] = -0.0
        actual[132:134] = [0.25, 0.5]
        self.assertEqual(probe.compare(actual, expected), dict(differing=3, rows=2, max_abs=0.5))

    def test_partial_results_and_wrong_statistics_are_rejected(self):
        variants = probe.configs()
        stats = np.zeros((len(variants), 4, 4), dtype="i4")
        stats[:, :, 3] = probe.ROWS // 32
        legacy = dict(differing=1, rows=1, max_abs=0.5)
        native = dict(differing=0, rows=0, max_abs=0.0)
        with self.assertRaisesRegex(RuntimeError, "host comparison"):
            probe.scores(variants, stats, legacy, native)
        stats[0, 0, :3] = [1, np.float32(0.5).view("i4"), 1]
        rows = probe.scores(variants, stats, legacy, native)
        self.assertEqual(len(rows), 7744)
        self.assertEqual(rows[-1]["index"], 0)
        self.assertEqual(rows[-1]["differing"], 1)
        stats[3, 1, 3] -= 1
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            probe.scores(variants, stats, legacy, native)
        stats[3, 1, 3] += 1
        stats[3, 1, 0] = 15
        with self.assertRaisesRegex(ValueError, "Invalid"):
            probe.scores(variants, stats, legacy, native)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "output"
            data = dict(results=[dict(index=0, differing=1)])
            probe.save(folder, data)
            with self.assertRaises(FileExistsError):
                probe.save(folder, dict(results=[dict(index=0, differing=0)]))
            self.assertEqual(json.loads((folder / "scores.json").read_bytes()), data)


if __name__ == "__main__":
    unittest.main()
