"""CPU tests of live/replay counts, raw strip reconstruction and SHA-only rows."""

from contextlib import redirect_stdout
import csv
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

    def test_large_strip_geometry_and_all_live_nodes(self):
        for resolution, counts in (((512, 512), (1, 2, 3, 1, 1, 2, 2)),
                                   ((768, 768), (1, 4, 7, 1, 2, 4, 4)),
                                   ((1024, 1024), (2, 6, 12, 2, 3, 6, 6)),
                                   ((832, 1216), (2, 6, 12, 2, 3, 6, 6)),
                                   ((1216, 832), (2, 6, 12, 2, 3, 6, 6))):
            w, h = resolution
            spec = check.specification(True, resolution)
            self.assertEqual(len(spec), 117)
            self.assertEqual(spec["conv2.in"][0], [h//8, w//8, 16])
            self.assertEqual(spec["decoder.upsamples.4.shortcut"][0], [h//4, w//4, 384])
            self.assertEqual(spec["decoder"][0], [h, w, 3])
            nodes = {}
            for key, (shape, _) in spec.items():
                plan = check.strip_plan(key, shape[0], resolution)
                self.assertEqual(sum(b-a for _, a, b, _ in plan), shape[0])
                for i, (lo, a, b, hi) in enumerate(plan, 1):
                    name = key if i == 1 else f"{key}.call{i}"
                    node = info([hi-lo, *shape[1:]], name=key, call=i)
                    check.check_info(name, node, resolution)
                    nodes[name] = node
            groups = check.grouped(nodes, resolution)
            stems = ("3.resample.1", "7.resample.1", "11.resample.1", "5.residual.2", "8.residual.3", "14.residual.6")
            self.assertEqual(tuple(len(groups["decoder.upsamples." + s]) for s in stems)
                             + (len(groups["decoder.head.2"]),), counts)
            nodes.pop(groups["decoder.head.2"][-1])
            with self.assertRaisesRegex(ValueError, "Missing or extra"):
                check.grouped(nodes, resolution)
        for height, row in ((1216, 102), (832, 70)):
            strips = check.strip_plan("decoder.upsamples.11.resample.1", height, (2048-height, height))
            self.assertEqual(strips[0], (0, 0, row, row+2))
            self.assertEqual(strips[-1], (11*row-2, 11*row, height, height))
        with self.assertRaises(ValueError):
            check.specification(True, (1024, 768))
        with self.assertRaises(ValueError):
            check.check_info("decoder", info([1216, 832, 3]), (1216, 832))

    def test_rectangular_crop_discards_halos_only(self):
        size = (832, 1216)
        name = "decoder.upsamples.8.residual.2"
        x = np.arange(608 * 3, dtype="<u2").reshape(608, 3, 1)
        keys, paths, nodes = [], {}, {}
        plan = check.strip_plan(name, len(x), size)
        self.assertEqual(plan, [(0, 0, 203, 205), (201, 203, 406, 408), (404, 406, 608, 608)])
        for i, (lo, a, b, hi) in enumerate(plan, 1):
            key = name if i == 1 else f"{name}.call{i}"
            y = x[lo:hi].copy()
            y[:a-lo] = 0x4000
            y[b-lo:] = 0x4000
            nodes[key] = info(y.shape, name=name, call=i, sha256=digest(y), file=key + ".bin")
            (self.root / (key + ".bin")).write_bytes(y.tobytes())
            keys.append(key)
            paths[key] = self.root, nodes[key]
        native = dict(index=0, origin="live")
        self.assertEqual(check.compare_node(name, native, x, nodes, keys, paths, size)["status"], "equal")
        x[203, 1, 0] = 0x4000
        report = check.compare_node(name, native, x, nodes, keys, paths, size)
        self.assertEqual((report["differing"], report["first_hwc"]), (1, [203, 1, 0]))

    def test_seam_inventory_is_optional_and_exact(self):
        size = (832, 1216)
        self.assertIsNone(check.seam_inventory(self.root, size, False))
        with self.assertRaisesRegex(ValueError, "Missing"):
            check.seam_inventory(self.root, size, True)
        folder = self.root / "seams"
        folder.mkdir()
        names = {f"decoder.upsamples.{i}.residual.{j}.bin" for i in (8, 9, 10) for j in (2, 3, 4)}
        for name in names:
            (folder / name).touch()
        self.assertEqual(check.seam_inventory(self.root, size, False), folder)
        with self.assertRaisesRegex(ValueError, "rectangular"):
            check.seam_inventory(self.root, (1024, 1024), False)
        extra = folder / "extra.txt"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "file set"):
            check.seam_inventory(self.root, size, True)
        extra.unlink()
        one = folder / names.pop()
        one.unlink()
        with self.assertRaisesRegex(ValueError, "file set"):
            check.seam_inventory(self.root, size, False)
        one.mkdir()
        with self.assertRaisesRegex(ValueError, "Invalid seam"):
            check.seam_inventory(self.root, size, False)

    def make_seams(self, name, resolution, local, native=None, ref=None):
        folder = (native or self.root) / "seams"
        ref = ref or self.root
        folder.mkdir(exist_ok=True)
        w, h = resolution
        values = np.zeros((2, w // 2, 192), "<u2")
        values[:, 17, 3] = [0x3f80, 0x4000]
        values.tofile(folder / (name + ".bin"))
        plan = check.strip_plan(name, h // 2, resolution)
        paths = {}
        for i, y in enumerate(local):
            key = f"{name}.call{i+2}"
            lo, _, _, hi = plan[i+1]
            strip = np.zeros((hi-lo, w // 2, 192), "<u2")
            strip[y] = values[i]
            strip.tofile(ref / (key + ".bin"))
            meta = info(strip.shape, name=name, call=i+2, file=key + ".bin", sha256=digest(strip), op="test")
            paths[key] = ref, meta
        return folder, values, paths

    def test_raw_seams_use_call_local_rows_and_whole_strip_hashes(self):
        name = "decoder.upsamples.8.residual.2"
        with patch.object(check, "SEAM_KEYS", (name,)):
            for size, cut, local in (((832, 1216), 406, (205, 1)), ((1216, 832), 278, (141, 1))):
                folder, values, paths = self.make_seams(name, size, local)
                rows = check.compare_seams(folder, paths, size)
                self.assertEqual([r["status"] for r in rows], ["equal", "equal"])
                self.assertEqual([r["global_y"] for r in rows], [cut, cut-1])
                self.assertEqual([r["local_y"] for r in rows], list(local))
                self.assertEqual(rows[1]["reference_sha256"], digest(values[1]))
                self.assertEqual(rows[0]["strip_sha256"], paths[name + ".call2"][1]["sha256"])
            path = folder / (name + ".bin")
            values[1, 2, 1] = 0x8000  # Negative zero must still differ from positive zero.
            values.tofile(path)
            rows = check.compare_seams(folder, paths, size)
            self.assertEqual([r["differing"] for r in rows], [0, 1])
            self.assertEqual(rows[1]["first_hwc"], [277, 2, 1])
            with self.assertRaisesRegex(ValueError, "complete raw"):
                check.compare_seams(folder, {}, size)
            key = name + ".call2"
            with patch.dict(paths[key][1], file="../" + key + ".bin"), self.assertRaisesRegex(ValueError, "metadata"):
                check.compare_seams(folder, paths, size)
            # Changing a row outside the two seams must still invalidate the full SHA.
            with (self.root / (key + ".bin")).open("r+b") as stream:
                stream.write(b"\x01\x00")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                check.compare_seams(folder, paths, size)
            values[0, 0, 0] = 0x7f80
            values.tofile(path)
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                check.compare_seams(folder, paths, size)
            values[:1].tofile(path)
            with self.assertRaisesRegex(ValueError, "size"):
                check.compare_seams(folder, paths, size)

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

    def test_large_source_binding_and_native_output_digests(self):
        # Exercise the real layout, RGB truncation and provenance checks while
        # keeping this fixture to the two endpoints. Inventory is tested above.
        w, h = 832, 1216
        forge = self.root / "install/forge"
        forge.mkdir(parents=True)
        capture = self.root / "full"
        (capture / "diag").mkdir(parents=True)
        ref, native = self.root / "decoder", self.root / "native"
        ref.mkdir()
        native.mkdir()
        runtime = dict(profile="default", precision=dict(vae={"torch.bfloat16": 126892531}),
                       attention=dict(vae="pytorch_attention_vae"))
        full = dict(runtime, args=dict(forge=str(forge)))
        check.write(capture / "manifest.json", full)
        inp = np.zeros((h//8, w//8, 16), "<u2")
        inp[2, 1, 5] = 0x3f80
        out = np.zeros((h, w, 3), "<u2")
        out[3, 5] = [0x3f80, 0x4000, 0xbf80]
        rgb = np.full(out.shape, 127, np.uint8)
        rgb[3, 5] = [255, 255, 0]
        z = check.widen(inp).transpose(2, 0, 1).copy()
        vae = check.widen(out)
        files = {"diag/vae.input.bin": digest(z), "vae.bin": digest(vae), "rgb.bin": digest(rgb.astype("<f4"))}
        z.tofile(capture / "diag/vae.input.bin")
        vae.tofile(capture / "vae.bin")
        source = dict(files=files, resolution=[w, h], reference=str(capture), rgb_sha256=digest(rgb))
        spec, nodes, actual = {}, {}, {}
        for i, (name, x) in enumerate((("conv2.in", inp), ("decoder", out))):
            spec[name] = (list(x.shape), "live")
            nodes[name] = info(x.shape, name=name, call=1, sha256=digest(x), op="test")
            actual[name] = info(x.shape, file=name + ".bin", origin="live", index=i)
            x.tofile(native / (name + ".bin"))
        check.write(ref / "manifest.json", dict(nodes=nodes, source=source, runtime=runtime))
        check.write(ref / "results.json", dict(nodes=2, manifest_sha256=digest((ref / "manifest.json").read_bytes())))
        check.write(native / "manifest.json", dict(backend="cuda", byte_order="little", nodes=actual, all=False))
        with (patch.object(check, "verify_source", return_value=(full, source)) as verify,
              patch.object(check, "check_runtime") as runtime_check,
              patch.object(check, "specification", return_value=spec), redirect_stdout(StringIO())):
            self.assertEqual(check.run([ref], native, self.root / "exact", capture), 0)
            self.assertNotIn("seams", json.loads((self.root / "exact/results.json").read_bytes()))
            verify.assert_called_once_with(capture, forge, large=True)
            runtime_check.assert_called_once_with(runtime, full, large=True)
            with self.assertRaisesRegex(ValueError, "Missing"):
                check.run([ref], native, self.root / "missing", capture, require_seams=True)
            with self.assertRaisesRegex(ValueError, "provenance"):
                check.reference_manifests([ref])
            with patch.dict(source, resolution=[h, w]), self.assertRaisesRegex(ValueError, "source"):
                check.reference_manifests([ref], (full, source))
            # Keep one real, full-width pair of strips for the report and exit-code test.
            extra = self.root / "with-strips"
            merged = self.root / "with-seams"
            extra.mkdir()
            merged.mkdir()
            inp.tofile(merged / "conv2.in.bin")
            out.tofile(merged / "decoder.bin")
            check.write(merged / "manifest.json", dict(backend="cuda", byte_order="little", nodes=actual, all=True))
            name = "decoder.upsamples.10.residual.4"
            folder, values, paths = self.make_seams(name, (w, h), (205, 1), merged, extra)
            strips = nodes | {key: record for key, (_, record) in paths.items()}
            first = np.zeros((205, w//2, 192), "<u2")
            strips[name] = info(first.shape, name=name, call=1, sha256=digest(first), op="test")
            check.write(extra / "manifest.json", dict(nodes=strips, source=source, runtime=runtime))
            check.write(extra / "results.json", dict(nodes=len(strips),
                        manifest_sha256=digest((extra / "manifest.json").read_bytes())))
            with patch.object(check, "SEAM_KEYS", (name,)):
                self.assertEqual(check.run([extra], merged, self.root / "seam-ok", capture, True), 0)
                values[::-1].tofile(folder / (name + ".bin"))
                report = self.root / "seam-diff"
                self.assertEqual(check.run([extra], merged, report, capture), 1)
                result = json.loads((report / "results.json").read_bytes())
                self.assertEqual(result["native"]["endpoint_errors"], [])
                self.assertEqual(result["summary"]["live"]["equal"], 2)
                self.assertEqual(result["seams"]["different"], 2)
                with (report / "seams.csv").open(encoding="utf-8") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual([row["local_y"] for row in rows], ["205", "1"])
            out[10, 5, 2] = 0x3f80
            out.tofile(native / "decoder.bin")
            self.assertEqual(check.run([ref], native, self.root / "diff", capture), 1)
            result = json.loads((self.root / "diff/results.json").read_bytes())
            self.assertEqual(result["native"]["endpoint_errors"], ["vae.bin", "rgb.bin", "rgb_u8"])
            out.astype("<u2").tofile(capture / "vae.bin")
            with self.assertRaisesRegex(ValueError, "vae.bin"):
                check.run([ref], native, self.root / "tamper", capture)


if __name__ == "__main__":
    unittest.main()
