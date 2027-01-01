"""CPU tests of live/replay counts, raw strip reconstruction and SHA-only rows."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_sage_vae as check


def digest(x):
    return hashlib.sha256(x).hexdigest()


def info(shape, **fields):
    return dict(shape=list(shape), dtype="bfloat16", layout="HWC",
                bytes=int(np.prod(shape)) * 2, **fields)


class WanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_order_and_origins(self):
        for full, total, replay in ((False, 16, 2), (True, 117, 29)):
            spec = check.specification(full)
            self.assertEqual(len(spec), total)
            self.assertEqual(sum(k == "norm_replay" for _, k in spec.values()), replay)
            self.assertEqual(spec["decoder.middle.0.residual.0"], ([64, 64, 384], "norm_replay"))
            self.assertEqual(spec["decoder.middle.1.norm"], ([64, 64, 384], "live"))
            self.assertEqual(spec["decoder"], ([512, 512, 3], "live"))
        self.assertEqual(spec["decoder.upsamples.4.shortcut"], ([128, 128, 384], "live"))
        self.assertEqual(spec["decoder.upsamples.11.resample.1"], ([512, 512, 96], "live"))

    def strips(self, name, value, corrupt_halo=False):
        nodes, keys, paths = {}, [], {}
        plan = check.strip_plan(name, len(value))
        for index, (lo, a, b, hi) in enumerate(plan, 1):
            key = name if index == 1 else f"{name}.call{index}"
            piece = value[lo:hi].copy()
            if corrupt_halo:
                piece[:a-lo] = 0x3f80
                piece[b-lo:] = 0x4000
            node = info(piece.shape, name=name, call=index, sha256=digest(piece), file=key + ".bin")
            (self.root / node["file"]).write_bytes(piece.tobytes())
            nodes[key] = node
            keys.append(key)
            paths[key] = self.root, node
        return nodes, keys, paths

    def test_scale_before_crop(self):
        name = "decoder.upsamples.11.resample.1"
        self.assertEqual(check.strip_plan(name, 512),
                         [(0, 0, 172, 174), (170, 172, 344, 346), (342, 344, 512, 512)])
        x = np.arange(512 * 3 * 2, dtype="<u2").reshape(512, 3, 2)
        nodes, keys, paths = self.strips(name, x, True)
        parent = "decoder.upsamples.11"
        nodes[parent] = dict(sha256=digest(x))
        y = x.copy()
        y[172, 0, 1] = 0x4000
        row = check.compare_node(name, dict(index=0, origin="live"), y, nodes, keys, paths)
        self.assertEqual((row["differing"], row["first_hwc"]), (1, [172, 0, 1]))
        self.assertEqual(row["method"], "strips_cropped")
        row = check.compare_node(name, dict(index=0, origin="live"), y, nodes, keys, {})
        self.assertEqual(row["status"], "different")
        self.assertIsNone(row["differing"])
        self.assertEqual(row["method"], "assembled_" + parent)
        nodes[parent]["sha256"] = digest(y)
        with self.assertRaisesRegex(ValueError, "Reassembled"):
            check.reference_values(name, y, nodes, keys, paths)

    def test_missing_convolution_halo_is_inconclusive(self):
        x = np.arange(512 * 2, dtype="<u2").reshape(512, 1, 2)
        name = "decoder.upsamples.12.residual.3"
        nodes, keys, paths = self.strips(name, x, True)
        replay = dict(index=0, origin="norm_replay")
        row = check.compare_node(name, replay, x, nodes, keys, paths)
        self.assertEqual((row["status"], row["differing"]), ("equal", 0))
        paths.pop(keys[-1])
        row = check.compare_node(name, replay, x, nodes, keys, paths)
        self.assertEqual(row["status"], "unverified")
        self.assertIsNone(row["differing"])
        self.assertEqual(check.summary([row])["norm_replay"]["unverified"], 1)
        self.assertEqual(check.summary([row])["live"]["nodes"], 0)

    def test_complete_strip_hashes(self):
        name = "decoder.head.1"
        x = np.arange(512, dtype="<u2").reshape(512, 1, 1)
        nodes, keys, _ = self.strips(name, x)
        row = check.compare_node(name, dict(index=1, origin="live"), x, nodes, keys, {})
        self.assertEqual((row["status"], row["method"]), ("equal", "strip_sha256"))
        self.assertIsNone(row["reference_sha256"])
        with patch.object(check, "specification", return_value={name: (list(x.shape), "live")}):
            self.assertEqual(check.grouped(nodes)[name], keys)
            nodes[keys[-1]]["call"] = 1
            with self.assertRaisesRegex(ValueError, "Missing or repeated"):
                check.grouped(nodes)

    def test_raw_bits_and_file_validation(self):
        x = np.zeros((1, 2, 1), "<u2")
        nodes, keys, paths = self.strips("conv2", x)
        x[0, 1, 0] = 0x8000
        row = check.compare_node("conv2", dict(index=0, origin="live"), x, nodes, keys, paths)
        self.assertEqual((row["status"], row["differing"], row["max_abs"]), ("different", 1, 0.0))
        path = self.root / "conv2.bin"
        for bad in (bytes(3), x.tobytes(), np.full_like(x, 0xff80).tobytes()):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                check.tensor(self.root, "conv2", nodes["conv2"])
        for fields in (dict(file="../conv2.bin"), dict(layout="CHW"), dict(dtype="float16"),
                       dict(shape=[1, 1, True]), dict(bytes=5)):
            with self.assertRaises(ValueError):
                check.check_info("conv2", nodes["conv2"] | fields)

    def fixture(self, label, data):
        root = self.root / label
        root.mkdir()
        key = "conv2"
        if label == "native":
            node = info(data.shape, file=key + ".bin", origin="live", index=0)
            (root / node["file"]).write_bytes(data.tobytes())
            meta = dict(all=False, backend="cuda", byte_order="little", nodes={key: node})
        else:
            node = info(data.shape, name=key, call=1, sha256=digest(data), op="CausalConv3d")
            runtime = dict(profile="default", precision=dict(vae={"torch.bfloat16": 126892531}),
                           attention=dict(vae="pytorch_attention_vae"))
            meta = dict(runtime=runtime, source=dict(files=check.DIGESTS), nodes={key: node})
        raw = json.dumps(meta).encode()
        (root / "manifest.json").write_bytes(raw)
        if label != "native":
            check.write(root / "results.json", dict(manifest_sha256=digest(raw), nodes=1))
        return root

    def test_end_to_end_hash_only_and_conflicting_reference(self):
        x = np.zeros((1, 2, 3), "<u2")
        ref = self.fixture("reference", x)
        other = self.fixture("other", x + 1)
        native = self.fixture("native", x)
        out = self.root / "report"
        with patch.object(check, "specification", return_value={"conv2": (list(x.shape), "live")}):
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                check.run([ref, other], native, out)
            with redirect_stdout(StringIO()):
                self.assertEqual(check.run([ref], native, out), 0)
                (native / "conv2.bin").write_bytes((x + 1).tobytes())
                self.assertEqual(check.run([ref], native, self.root / "diff"), 1)
            self.assertTrue((out / "report.csv").exists())
            result = json.loads((self.root / "diff/results.json").read_bytes())
            self.assertEqual(result["summary"]["live"]["first_difference"], "conv2")
            self.assertIsNone(result["comparisons"][0]["differing"])
            for conflict in (out, ref / "new", native / "new"):
                with self.assertRaisesRegex(ValueError, "fresh"):
                    check.run([ref], native, conflict)
            path = native / "manifest.json"
            data = json.loads(path.read_bytes())
            data["nodes"]["conv2"]["origin"] = "norm_replay"
            path.write_text(json.dumps(data), "utf-8")
            with self.assertRaisesRegex(ValueError, "origin"):
                check.native_manifest(native)
            with (ref / "manifest.json").open("ab") as file:
                file.write(b" ")
            with self.assertRaisesRegex(ValueError, "provenance"):
                check.reference_manifests([ref])


if __name__ == "__main__":
    unittest.main()
