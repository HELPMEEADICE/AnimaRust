"""CPU-only tests for SageAttention replay provenance, layout and bit checks."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_sage_block as replay


def manifest(root, path, value):
    payload = json.dumps(value).encode()
    path.write_bytes(payload)
    return dict(manifest=path.relative_to(root).as_posix(), sha256=hashlib.sha256(payload).hexdigest())


def tensor_fixture(folder, kind, queries, keys):
    specs = replay.probe.specs(2, queries, keys)
    raw = {}
    source = {}
    for key, (dtype, shape) in specs.items():
        values = np.zeros(shape, replay.probe.DTYPES[dtype])
        if key in ("q", "k", "v", "out"):
            # A different pattern per branch, head and token detects both
            # layout mistakes and swapped branches without needing Torch.
            values.flat[:] = np.arange(values.size, dtype=np.uint32) % 1021
            values[0, 0, 0, 0] = 0x8000  # negative zero must retain its sign bit
            native = values.transpose(0, 2, 1, 3)
            name = f"{kind}_attn." + ("output_proj.in" if key == "out" else key)
            if key == "out":
                native = native.reshape(2, queries, 2048)
            elif kind == "cross" and key in ("k", "v"):
                native = native[:, None]
            source[name] = dict(dtype=dtype, shape=list(native.shape),
                                sha256=hashlib.sha256(native.tobytes()).hexdigest())
        data = values.tobytes()
        (folder / (key + ".bin")).write_bytes(data)
        raw[key] = dict(shape=shape, dtype=dtype, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                        source_stride=[s // values.itemsize for s in values.strides])
    return dict(step=3, index=7, cfg=[1, 0], tensors=source), raw


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / "diag/dit"
        self.step = self.trace / "step3"
        self.folder = self.step / "block7"
        self.folder.mkdir(parents=True)

    def chain(self, index=7):
        detail = dict(step=3, index=index, cfg=[1, 0], profile="default", attention="attention_sage")
        block_ref = manifest(self.root, self.folder / "manifest.json", detail)
        state = dict(step=3, cfg=[1, 0], details={"block7": block_ref})
        step_ref = manifest(self.root, self.step / "manifest.json", state)
        trace = dict(inspect=[[3, 7]], steps=[{}, {}, step_ref])
        return dict(trace_dit=manifest(self.root, self.trace / "manifest.json", trace))

    def test_selected_hash_chain(self):
        meta = self.chain()
        detail, source = replay.selected(self.folder, meta)
        self.assertEqual((detail["step"], detail["index"]), (3, 7))
        self.assertEqual(source["block_manifest"]["manifest"], "diag/dit/step3/block7/manifest.json")
        for folder in (self.folder, self.step, self.trace):
            meta = self.chain()
            with (folder / "manifest.json").open("ab") as file:
                file.write(b" ")
            with self.subTest(folder=folder), self.assertRaises(ValueError):
                replay.selected(self.folder, meta)

    def test_block_substitution(self):
        with self.assertRaisesRegex(ValueError, "block index"):
            replay.selected(self.folder, self.chain(index=0))
        with self.assertRaisesRegex(ValueError, "not in the DiT trace"):
            replay.selected(self.step / "block6", self.chain())
        for path in ("diag/block", "diag/dit/step0/block1", "step3/block7", "diag/dit/step3/block07"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                replay.locate(self.root / path)

    def test_bitwise_round_trip(self):
        for kind, n in (("self", 16), ("cross", 7)):
            detail, info = tensor_fixture(self.root, kind, 16, n)
            row = replay.plan(detail, kind)
            self.assertEqual(row["source"], f"dit.blocks.7.{kind}_attn")
            self.assertEqual(row["case"], f"2x16x{n}")
            self.assertEqual(replay.verify_raw(self.root, info, row), row["original_sha256"])

    def test_rehashed_signed_zero_in_input_or_output(self):
        for key in ("q", "k", "v", "out"):
            detail, info = tensor_fixture(self.root, "cross", 16, 7)
            row = replay.plan(detail, "cross")
            path = self.root / (key + ".bin")
            data = bytes(2) + path.read_bytes()[2:]
            path.write_bytes(data)
            info[key]["sha256"] = hashlib.sha256(data).hexdigest()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "original Forge"):
                replay.verify_raw(self.root, info, row)

    def test_plan_rejects_bad_type_and_ambiguous_directory(self):
        detail, _ = tensor_fixture(self.root, "cross", 16, 7)
        detail["tensors"]["cross_attn.k"]["dtype"] = "float16"
        with self.assertRaisesRegex(ValueError, "cross_attn.k"):
            replay.plan(detail, "cross")
        detail, _ = tensor_fixture(self.root, "cross", 16, 16)
        with self.assertRaisesRegex(ValueError, "unambiguously"):
            replay.plan(detail, "cross")

    def test_all_files_required(self):
        detail, info = tensor_fixture(self.root, "self", 16, 16)
        row = replay.plan(detail, "self")
        (self.root / "q_scale.bin").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "q_scale"):
            replay.verify_raw(self.root, info, row)
        info.pop("v_permuted")
        with self.assertRaisesRegex(ValueError, "Missing"):
            replay.verify_raw(self.root, info, row)

    def test_output_protection(self):
        ref = self.root / "reference"
        forge = self.root / "installation/forge"
        for candidate in (self.folder, self.trace / "new", ref / "new", forge.parent / "new"):
            with self.subTest(path=candidate), self.assertRaises(ValueError):
                replay.validate_output(candidate, self.trace, ref, forge)
        replay.validate_output(self.root / "new", self.trace, ref, forge)


if __name__ == "__main__":
    unittest.main()
