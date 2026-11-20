"""Counter-example tests for the G01 semantic index and catalog re-verification.

All fixtures are synthetic temp directories: minimal safetensors/npy/npz
containers built byte-by-byte, a previous catalog document, and a checkpoint
tree that gets tampered with. No real checkpoint is read and nothing is
executed; the tests prove drift fails closed and re-reads are consistent.
"""
from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import model_catalog as mc  # noqa: E402
from research.deployment_efficiency import semantic_index as si  # noqa: E402


def write_safetensors(path, tensors):
    """tensors: {name: (shape, dtype, nbytes)} - header only plus zero fill."""
    header, offset = {}, 0
    for name, (shape, dtype, nbytes) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x00" * offset)


class SemanticIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "a.json").write_text('{"ok": 1}', encoding="utf-8")
        (self.root / "bad.json").write_text('{"ok": ', encoding="utf-8")
        (self.root / "notes.md").write_text("# hi", encoding="utf-8")
        (self.root / "img.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
        (self.root / "bin.dat").write_bytes(b"\x00\x01binary")
        np.save(self.root / "arr.npy", np.arange(6).reshape(2, 3))
        np.savez(self.root / "store.npz", x=np.arange(3))
        write_safetensors(self.root / "w.safetensors",
                          {"w": ([2, 2], "F32", 16), "b": ([3], "I64", 24)})

    def tearDown(self):
        self.tmp.cleanup()

    def index(self, **kwargs):
        return si.build_index(self.root, progress_every=0, **kwargs)

    def test_classification_and_container_metadata(self):
        records, exceptions = self.index()
        self.assertEqual(exceptions, [])
        by_path = {r["path"]: r for r in records}
        self.assertEqual(by_path["a.json"]["parse_status"], "json_ok")
        self.assertEqual(by_path["bad.json"]["parse_status"], "json_invalid")
        self.assertEqual(by_path["notes.md"]["category"], "text_doc")
        self.assertEqual(by_path["img.png"]["category"], "image")
        self.assertEqual(by_path["bin.dat"]["category"], "binary_unknown")
        self.assertEqual(by_path["arr.npy"]["container"]["shape"], [2, 3])
        self.assertEqual(by_path["arr.npy"]["container"]["dtype"], "int64")
        self.assertEqual(by_path["store.npz"]["container"]["n_members"], 1)
        weights = by_path["w.safetensors"]["container"]
        self.assertEqual(weights["n_tensors"], 2)
        self.assertEqual(weights["total_numel"], 7)
        self.assertEqual(weights["dtypes"], ["F32", "I64"])

    def test_every_small_file_is_hashed_and_reread_is_consistent(self):
        first, _ = self.index()
        second, _ = self.index()
        strip = lambda records: {r["path"]: r for r in records}  # noqa: E731
        a, b = strip(first), strip(second)
        self.assertEqual(set(a), set(b))
        for path in a:
            self.assertEqual(a[path].get("sha256"), b[path].get("sha256"))
        self.assertIsNotNone(a["a.json"]["sha256"])

    def test_tensor_listing_only_for_requested_paths(self):
        records, _ = self.index(include_shapes_for=[self.root / "w.safetensors"])
        by_path = {r["path"]: r for r in records}
        self.assertIn("tensors", by_path["w.safetensors"]["container"])
        self.assertEqual(by_path["w.safetensors"]["container"]["tensors"][0]["name"], "b")

    def test_problem_file_lists_non_text_and_invalid(self):
        records, exceptions = self.index()
        out = si.write_outputs(records, exceptions, self.root / "out")
        problems = (self.root / "out" / "UNREADABLE_OR_BINARY.jsonl").read_text(
            encoding="utf-8").splitlines()
        paths = {json.loads(line)["path"] for line in problems}
        self.assertIn("bad.json", paths)
        self.assertIn("bin.dat", paths)
        self.assertIn("img.png", paths)
        self.assertNotIn("a.json", paths)
        self.assertEqual(out["summary"]["files"], len(records))

    def test_excluded_paths_never_appear(self):
        records, _ = self.index(exclude_abs=(self.root / "out",))
        (self.root / "out").mkdir(exist_ok=True)
        (self.root / "out" / "SEMANTIC_FILE_INDEX.jsonl").write_text("x")
        paths = {r["path"] for r in records}
        self.assertTrue(all(not p.startswith("out/") for p in paths))


class CatalogReverificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tree = Path(self.tmp.name)
        self.ckpt = self.tree / "final_model"
        self.ckpt.mkdir()
        write_safetensors(self.ckpt / "model.safetensors",
                          {"w": ([2, 2], "F32", 16)})
        (self.ckpt / "config.json").write_text('{"type": "act"}', encoding="utf-8")
        self.previous_entry = {
            "model_id": "hist_act_a0",
            "weights_path": str(self.ckpt),
            "policy_type": "act",
            "serving_variant": "act_a0",
            "exists": True,
            "comparable": True,
            "parameter_count": 4,
            "inference_weights_bytes": 16,
            "weights_sha256": None,
            "files": {
                "model.safetensors": {
                    "bytes": (self.ckpt / "model.safetensors").stat().st_size,
                    "sha256": mc.sha256_file(self.ckpt / "model.safetensors")},
                "config.json": {
                    "bytes": (self.ckpt / "config.json").stat().st_size,
                    "sha256": mc.sha256_file(self.ckpt / "config.json")},
            },
        }

    def tearDown(self):
        self.tmp.cleanup()

    def reverify(self, **kwargs):
        entry = {"model_id": "hist_act_a0", "weights_path": str(self.ckpt),
                 "policy_type": "act", "first_round_candidate": True}
        return mc.reverify_entry(entry, self.previous_entry,
                                 include_tensors=True, **kwargs)

    def test_unchanged_bytes_verify_drift_free(self):
        rev, drift = self.reverify(buffer_numel=0)
        self.assertEqual(drift, [])
        self.assertTrue(rev["exists"])
        self.assertEqual(rev["header_tensor_numel"], 4)
        self.assertTrue(rev["state_dict_numel_reconciled"])
        self.assertEqual(len(rev["safetensors"]["tensors"]), 1)
        self.assertEqual(rev["safetensors"]["tensors"][0]["shape"], [2, 2])

    def test_unreconciled_semantics_fail_closed(self):
        _rev, drift = self.reverify()
        self.assertTrue(any("unreconciled" in d for d in drift))

    def test_wrong_buffer_numel_fails_closed(self):
        _rev, drift = self.reverify(buffer_numel=7)
        self.assertTrue(any("does not equal" in d for d in drift))

    def test_buffer_difference_reconciles(self):
        write_safetensors(self.ckpt / "model.safetensors",
                          {"w": ([2, 2], "F32", 16), "running_var": ([3], "F32", 12)})
        self.previous_entry["parameter_count"] = 4
        self.previous_entry["files"]["model.safetensors"] = {
            "bytes": (self.ckpt / "model.safetensors").stat().st_size,
            "sha256": mc.sha256_file(self.ckpt / "model.safetensors")}
        rev, drift = self.reverify(buffer_numel=3)
        self.assertEqual(drift, [])
        self.assertEqual(rev["header_tensor_numel"], 7)
        self.assertTrue(rev["state_dict_numel_reconciled"])

    def test_tampered_weights_fail_closed(self):
        write_safetensors(self.ckpt / "model.safetensors",
                          {"w": ([2, 2], "F32", 16), "extra": ([1], "F32", 4)})
        rev, drift = self.reverify(buffer_numel=0)
        self.assertTrue(any("sha256 drift: model.safetensors" in d for d in drift))
        self.assertEqual(rev["header_tensor_numel"], 5)  # truth moved with bytes
        self.assertTrue(any("does not equal" in d for d in drift))

    def test_parameter_count_mismatch_fails_closed(self):
        self.previous_entry["parameter_count"] = 999
        _rev, drift = self.reverify(buffer_numel=0)
        self.assertTrue(any("does not equal" in d for d in drift))

    def test_new_and_removed_files_are_drift(self):
        (self.ckpt / "stray.bin").write_bytes(b"\x00")
        _rev, drift = self.reverify()
        self.assertTrue(any("not present in previous catalog" in d for d in drift))
        (self.ckpt / "config.json").unlink()
        _rev2, drift2 = self.reverify()
        self.assertTrue(any("file removed since previous catalog" in d
                            for d in drift2))

    def test_missing_directory_fails_closed(self):
        self.previous_entry["files"] = {}
        entry = {"model_id": "hist_act_a0", "weights_path": str(self.tree / "gone"),
                 "policy_type": "act", "first_round_candidate": True}
        _rev, drift = mc.reverify_entry(entry, self.previous_entry)
        self.assertEqual(drift, ["weights directory missing"])

    def test_build_catalog_reverified_marks_and_blocks_drift(self):
        import research.deployment_efficiency.model_catalog as module

        entry = {"model_id": "m1", "weights_path": str(self.ckpt),
                 "policy_type": "act", "serving_variant": "act_a0",
                 "first_round_candidate": True}
        previous = {"schema": "deployment-model-catalog-v1",
                    "first_round_candidates": ["m1"],
                    "entries": [dict(self.previous_entry, model_id="m1")]}
        semantics = {"schema": "tensor-semantics-reconciliation-v1",
                     "models": {"m1": {"reconciled": True,
                                       "probe": {"buffer_count": 0}}}}
        semantics_path = self.tree / "semantics.json"
        semantics_path.write_text(json.dumps(semantics), encoding="utf-8")
        original = module.candidates
        module.candidates = lambda: [entry]
        try:
            catalog = module.build_catalog_reverified(
                rev_001_path=self._write(previous), semantics_path=semantics_path)
            self.assertEqual(catalog["status"], "REVERIFIED_OK")
            self.assertEqual(catalog["drifted_entries"], [])
            write_safetensors(self.ckpt / "model.safetensors",
                              {"w": ([2, 2], "F32", 16), "x": ([1], "F32", 4)})
            catalog = module.build_catalog_reverified(
                rev_001_path=self._write(previous), semantics_path=semantics_path)
            self.assertEqual(catalog["status"], "ASSET_DRIFTED")
            self.assertEqual(catalog["drifted_entries"], ["m1"])
            blocked = catalog["entries"][0]
            self.assertFalse(blocked["comparable"])
            self.assertIn("ASSET_DRIFT", blocked["blocked_reason"])
        finally:
            module.candidates = original

    def _write(self, previous):
        path = self.tree / "prev_catalog.json"
        path.write_text(json.dumps(previous), encoding="utf-8")
        return path


if __name__ == "__main__":
    unittest.main()
