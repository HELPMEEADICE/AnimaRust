"""Negative tests for the additional release inventory check."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_matrix as audit


class MatrixTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.trace = self.root / "one/trace"
        self.trace.mkdir(parents=True)
        (self.trace.parent / "result.png").write_bytes(b"image")
        (self.trace / "step1.bin").write_bytes(b"\0\0\0\0")
        (self.trace / "extra.bin").write_bytes(b"extra")
        self.csv = self.root / "metrics.csv"
        self.csv.write_bytes(b"case,backend,passed,stage,max_abs,exact\none,cuda,True,step1,0,True\n")
        self.sha = self.fingerprint()

    def fingerprint(self):
        return audit.fingerprint(audit.inventory(self.root, self.csv.read_bytes()))

    def failed(self, sha=None):
        return audit.verify_group(self.root, 1, 1, 1, 4, sha or self.sha)["failures"]

    def test_all_groups(self):
        self.assertEqual(len({group[0].format(69) for group in audit.GROUPS}), 9)
        self.assertEqual([sum(g[i] for g in audit.GROUPS) for i in (1, 2, 3)], [65, 3823, 884])
        self.assertEqual(audit.digest(audit.LIMITS.read_bytes()), audit.LIMITS_SHA)

    def test_no_machine_specific_logs(self):
        (self.trace.parent / "diagnostics.log").write_bytes(b"ignored log")
        self.assertEqual(self.failed(), [])

    def test_negative_zero_in_latent(self):
        (self.trace / "step1.bin").write_bytes(b"\0\0\0\x80")
        self.assertEqual(self.failed(), ["files"])

    def test_unscored_tensor_and_paths_are_locked(self):
        (self.trace / "extra.bin").rename(self.trace / "other.bin")
        self.assertEqual(self.failed(), ["files"])

    def test_exact_and_passed_checked_separately(self):
        self.csv.write_bytes(self.csv.read_bytes().replace(b"True", b"False"))
        self.assertEqual(self.failed(self.fingerprint()), ["metrics", "steps"])

if __name__ == "__main__":
    unittest.main()
