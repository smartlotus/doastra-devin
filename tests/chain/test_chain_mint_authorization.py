"""Tests for the S3 ticket minter's freeze-pointer mode - the step that lets the chain carry S3.

The minter is the only place a launch authorization is written, so its load-bearing property is not
"can it produce a file" but "can it produce a file that could not authorize something else": digest,
cap and marker must all come from the frozen bytes, and a marker that already exists is reused only
when it still matches them.  Every case here runs against a temp root with the pointer and
FREEZE.json written by the test; nothing touches the real reports directory.
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from scripts import l1_chain_mint_authorization as minter  # noqa: E402

S1_AUTHORITY = {"schema": "l1-rc0-replication-v2-launch-authorization-v1",
                "authorized_by_user": "the user typed the instruction in the session",
                "instruction_verbatim": "开始依照计划书跑s1到s3，自动分析结果自动规划自动续跑",
                "instruction_received_utc": "2026-10-01T08:58:49Z"}
MARKER_REL = "reports/l1_m00_admission_20261001/LAUNCH_AUTHORIZATION_M01_METHOD_PILOT.json"


class PointerFixture(unittest.TestCase):
    digest = "abcdef0123456789" * 4

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.run_root = self.root / "runs" / "l1_m01_method_pilot_abcdef012345"
        self.run_root.mkdir(parents=True)
        self.marker = self.root / MARKER_REL
        self.marker.parent.mkdir(parents=True)

    def write_freeze(self, cap=15.0, protocol="L1_CHUNK_VALIDITY_PILOT_V2", digest=None):
        digest = self.digest if digest is None else digest
        (self.run_root / "FREEZE.json").write_text(json.dumps({
            "protocol": protocol, "protocol_digest": digest,
            "config": {"budget": {"total_active_hours_cap": cap}}}), encoding="utf-8")
        return digest

    def write_pointer(self, **over):
        pointer = {"protocol": "L1_CHUNK_VALIDITY_PILOT_V2", "protocol_digest": self.digest,
                   "digest12": self.digest[:12], "run_root": str(self.run_root),
                   "marker_required": str(self.marker)}
        pointer.update(over)
        path = self.root / "FREEZE_POINTER.json"
        path.write_text(json.dumps(pointer), encoding="utf-8")
        return path

    def mint_via_pointer(self, pointer):
        with mock.patch.object(minter, "ROOT", self.root), \
                mock.patch.object(minter, "S1_MARKER", self.root / "s1.json"):
            (self.root / "s1.json").write_text(json.dumps(S1_AUTHORITY), encoding="utf-8")
            code = minter.main(["--from-pointer", str(pointer)])
        return code


class FromPointerTests(PointerFixture):

    def test_ticket_fields_come_from_the_frozen_bytes_not_the_command_line(self):
        self.write_freeze(cap=15.0)
        self.mint_via_pointer(self.write_pointer())
        record = json.loads(self.marker.read_text(encoding="utf-8"))
        self.assertEqual(record["protocol_digest12"], self.digest[:12])
        self.assertEqual(record["cap_hours"], 15.0)
        self.assertEqual(record["authorized_actions"], ["full_pilot"])
        self.assertEqual(record["run"], str(self.run_root).replace("\\", "/"))
        self.assertIs(record["execution_enabled"], True)
        # the authority text is copied from the S1 marker, never retyped
        self.assertEqual(record["instruction_verbatim"], S1_AUTHORITY["instruction_verbatim"])
        self.assertTrue(any("M03" in line for line in record["scope_limits"]),
                        "a confirmation stage must not fit inside a development ticket")

    def test_a_pointer_whose_digest_is_not_the_freeze_digest_is_refused(self):
        self.write_freeze(digest="9" * 64)
        with self.assertRaises(SystemExit) as caught:
            self.mint_via_pointer(self.write_pointer())
        self.assertIn("drifting freeze pointer", str(caught.exception))
        self.assertFalse(self.marker.exists())

    def test_a_freeze_without_a_positive_cap_cannot_be_authorized(self):
        self.write_freeze(cap=0)
        with self.assertRaises(SystemExit) as caught:
            self.mint_via_pointer(self.write_pointer())
        self.assertIn("total_active_hours_cap", str(caught.exception))

    def test_a_matching_marker_is_reused_and_never_rewritten(self):
        self.write_freeze()
        pointer = self.write_pointer()
        self.mint_via_pointer(pointer)
        first = self.marker.read_text(encoding="utf-8")
        with mock.patch.object(minter, "mint",
                               side_effect=AssertionError("the minter re-minted an existing marker")):
            buf = io.StringIO()
            with mock.patch.object(minter, "ROOT", self.root), \
                    mock.patch.object(sys, "stdout", buf):
                code = minter.main(["--from-pointer", str(pointer)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(buf.getvalue())["written"], "ALREADY_PRESENT")
        self.assertEqual(self.marker.read_text(encoding="utf-8"), first)

    def test_an_existing_marker_that_no_longer_matches_is_not_silently_replaced(self):
        self.write_freeze(cap=15.0)
        self.marker.write_text(json.dumps({
            "protocol_digest12": self.digest[:12], "execution_enabled": True,
            "authorized_actions": ["full_pilot"], "cap_hours": 19.0}), encoding="utf-8")
        with self.assertRaises(SystemExit) as caught:
            with mock.patch.object(minter, "ROOT", self.root):
                minter.already_authorized(minter.from_pointer(
                    self.write_pointer()))
        self.assertIn("cap_hours", str(caught.exception))
        self.assertEqual(json.loads(self.marker.read_text(encoding="utf-8"))["cap_hours"], 19.0)

    def test_a_missing_pointer_mints_nothing(self):
        with self.assertRaises(SystemExit) as caught:
            with mock.patch.object(minter, "ROOT", self.root):
                minter.from_pointer(str(self.root / "absent.json"))
        self.assertIn("mint nothing", str(caught.exception))


class ExplicitModeTests(PointerFixture):

    def test_the_explicit_mode_still_demands_every_field(self):
        with self.assertRaises(SystemExit):
            minter.main(["--stage", "S3"])

    def test_print_only_writes_no_marker(self):
        self.write_freeze()
        pointer = self.write_pointer()
        with mock.patch.object(minter, "ROOT", self.root), \
                mock.patch.object(minter, "S1_MARKER", self.root / "s1.json"):
            (self.root / "s1.json").write_text(json.dumps(S1_AUTHORITY), encoding="utf-8")
            minter.main(["--from-pointer", str(pointer), "--print-only"])
        self.assertFalse(self.marker.exists())


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
