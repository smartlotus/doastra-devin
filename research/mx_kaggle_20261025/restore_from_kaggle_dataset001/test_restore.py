"""Tiny-fixture tests for the offline Kaggle dataset restore adapter."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from . import restore as adapter


def _ref(data: bytes) -> dict:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class RestoreFromKaggleDatasetTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="mx-restore-test-")
        self.root = Path(self._tmp.name)
        self.mounted = self.root / "mounted"
        self.mounted.mkdir()
        self.payload = {
            "C0.pt": b"checkpoint-c0" * 97,
            "nested/C1.pt": b"checkpoint-c1" * 53,
            "receipt.notes.txt": b"not a tensor\n",
        }
        for name, data in self.payload.items():
            target = self.mounted.joinpath(*Path(name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        self.receipt = self.root / "receipt.json"
        self.receipt.write_text(
            json.dumps({"files": {name: _ref(data) for name, data in self.payload.items()}}),
            encoding="utf-8",
        )
        self.destination = self.root / "restore001"

    def tearDown(self):
        self._tmp.cleanup()

    def _staging_dirs(self):
        return sorted(path.name for path in self.root.iterdir() if ".staging-" in path.name)

    def test_restores_exact_bytes(self):
        result = adapter.restore(self.mounted, self.receipt, self.destination)
        self.assertEqual(result["status"], adapter.STATUS_RESTORED)
        self.assertTrue(result["copied"])
        self.assertEqual(result["source_network_calls"], 0)
        for name, data in self.payload.items():
            self.assertEqual(self.destination.joinpath(*Path(name).parts).read_bytes(), data)
        self.assertEqual(self._staging_dirs(), [])

    def test_repeat_is_idempotent_and_read_only(self):
        adapter.restore(self.mounted, self.receipt, self.destination)
        before = {
            name: self.destination.joinpath(*Path(name).parts).stat().st_mtime_ns
            for name in self.payload
        }
        result = adapter.restore(self.mounted, self.receipt, self.destination)
        self.assertEqual(result["status"], adapter.STATUS_ALREADY)
        self.assertFalse(result["copied"])
        after = {
            name: self.destination.joinpath(*Path(name).parts).stat().st_mtime_ns
            for name in self.payload
        }
        self.assertEqual(before, after)

    def test_existing_partial_destination_is_refused_and_preserved(self):
        self.destination.mkdir()
        partial = self.destination / "C0.partial"
        partial.write_bytes(b"")
        with self.assertRaises(adapter.DestinationError):
            adapter.restore(self.mounted, self.receipt, self.destination)
        self.assertEqual(partial.read_bytes(), b"")
        self.assertFalse((self.destination / "C0.pt").exists())
        self.assertEqual(self._staging_dirs(), [])

    def test_existing_destination_with_extra_member_is_refused(self):
        adapter.restore(self.mounted, self.receipt, self.destination)
        (self.destination / "extra.bin").write_bytes(b"unexpected")
        with self.assertRaises(adapter.DestinationError):
            adapter.restore(self.mounted, self.receipt, self.destination)
        self.assertTrue((self.destination / "extra.bin").exists())
        self.assertEqual(self._staging_dirs(), [])

    def test_existing_destination_with_changed_bytes_is_refused(self):
        adapter.restore(self.mounted, self.receipt, self.destination)
        (self.destination / "C0.pt").write_bytes(b"x" * len(self.payload["C0.pt"]))
        with self.assertRaises(adapter.DestinationError):
            adapter.restore(self.mounted, self.receipt, self.destination)
        self.assertEqual((self.destination / "C0.pt").read_bytes(), b"x" * len(self.payload["C0.pt"]))

    def test_size_mismatch_refused_before_destination_creation(self):
        (self.mounted / "C0.pt").write_bytes(b"short")
        with self.assertRaises(adapter.SourceError):
            adapter.restore(self.mounted, self.receipt, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(self._staging_dirs(), [])

    def test_hash_mismatch_with_same_size_refused(self):
        data = bytearray(self.payload["C0.pt"])
        data[0] ^= 0xFF
        (self.mounted / "C0.pt").write_bytes(bytes(data))
        with self.assertRaises(adapter.SourceError):
            adapter.restore(self.mounted, self.receipt, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertEqual(self._staging_dirs(), [])

    def test_missing_source_refused(self):
        (self.mounted / "nested/C1.pt").unlink()
        with self.assertRaises(adapter.SourceError):
            adapter.restore(self.mounted, self.receipt, self.destination)
        self.assertFalse(self.destination.exists())

    def test_insufficient_free_space_refused(self):
        need = sum(len(data) for data in self.payload.values())
        with self.assertRaises(adapter.DestinationError):
            adapter.restore(
                self.mounted,
                self.receipt,
                self.destination,
                min_free_bytes=need + 10**18,
            )
        self.assertFalse(self.destination.exists())

    def test_missing_parent_refused(self):
        with self.assertRaises(adapter.DestinationError):
            adapter.restore(self.mounted, self.receipt, self.root / "absent/child")

    def test_receipt_rejects_escaping_names(self):
        for name in ("../escape", "/absolute", "a\\b", "."):
            with self.subTest(name=name):
                receipt = self.root / "bad.json"
                receipt.write_text(
                    json.dumps({"files": {name: _ref(b"x")}}), encoding="utf-8"
                )
                with self.assertRaises(adapter.ReceiptError):
                    adapter.restore(self.mounted, receipt, self.destination)
                self.assertFalse(self.destination.exists())

    def test_receipt_rejects_bad_hash_and_size(self):
        cases = (
            {"files": {"C0.pt": {"bytes": 1, "sha256": "not-a-hash"}}},
            {"files": {"C0.pt": {"bytes": -1, "sha256": "0" * 64}}},
            {"files": {}},
            {"no_files": True},
        )
        for value in cases:
            with self.subTest(value=value):
                receipt = self.root / "bad.json"
                receipt.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(adapter.ReceiptError):
                    adapter.restore(self.mounted, receipt, self.destination)

    def test_preflight_style_receipt_extra_keys_are_ignored(self):
        data = {
            "packet_sha256": "f" * 64,
            "provider_calls": 0,
            "files": {name: _ref(payload) for name, payload in self.payload.items()},
        }
        result = adapter.restore(self.mounted, data, self.destination)
        self.assertEqual(result["status"], adapter.STATUS_RESTORED)

    def test_source_symlink_refused(self):
        link = self.mounted / "link.pt"
        try:
            link.symlink_to(self.mounted / "C0.pt")
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation is not available")
        receipt = self.root / "link.json"
        receipt.write_text(
            json.dumps({"files": {"link.pt": _ref(self.payload["C0.pt"])}}), encoding="utf-8"
        )
        with self.assertRaises(adapter.SourceError):
            adapter.restore(self.mounted, receipt, self.destination)
        self.assertFalse(self.destination.exists())

    def test_cli_success_and_refusal_exit_codes(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = adapter.main([
                "--mounted", str(self.mounted),
                "--receipt", str(self.receipt),
                "--destination", str(self.destination),
            ])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["status"], adapter.STATUS_RESTORED)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = adapter.main([
                "--mounted", str(self.mounted),
                "--receipt", str(self.receipt),
                "--destination", str(self.destination),
            ])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["status"], adapter.STATUS_ALREADY)

        bad = self.root / "bad.json"
        bad.write_text(json.dumps({"files": {"../x": _ref(b"x")}}), encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = adapter.main([
                "--mounted", str(self.mounted),
                "--receipt", str(bad),
                "--destination", str(self.root / "refused"),
            ])
        payload = json.loads(out.getvalue())
        self.assertEqual(code, 2)
        self.assertEqual(payload["status"], adapter.STATUS_REFUSED)
        self.assertFalse((self.root / "refused").exists())


if __name__ == "__main__":
    unittest.main()
