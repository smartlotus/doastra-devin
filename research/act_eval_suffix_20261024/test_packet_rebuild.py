import json
import tempfile
import unittest
from pathlib import Path

from .packet_rebuild import OLD_PACKET, plan, validate_fixture, write_fixture
from .source_freeze import SOURCE_PATHS


class PacketRebuildTests(unittest.TestCase):
    def test_plan_is_explicitly_incomplete_and_offline(self):
        value = plan()
        self.assertEqual(value["status"], "PLAN_ONLY")
        self.assertTrue(value["fixture_only"])
        self.assertFalse(value["complete_packet"])
        self.assertFalse(value["cloud_admission"])
        self.assertEqual(value["provider_calls"], 0)
        self.assertEqual(len(value["source_rows"]), len(SOURCE_PATHS))
        self.assertTrue(value["packet_source_drift"] or value["closure_member_drift"])

    def test_fixture_roundtrip_is_new_and_hash_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fixture"
            manifest = write_fixture(destination)
            self.assertEqual(manifest["status"], "FIXTURE_ONLY_INCOMPLETE")
            checked = validate_fixture(destination)
            self.assertEqual(checked["status"], "FIXTURE_VALID")
            self.assertFalse((OLD_PACKET / "REBUILD_PLAN.json").exists())

    def test_existing_or_historical_destination_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                write_fixture(Path(directory))
            with self.assertRaises(ValueError):
                write_fixture(OLD_PACKET)

    def test_fixture_corruption_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fixture"
            write_fixture(destination)
            source = next((destination / "sources").rglob("*.py"))
            source.write_bytes(source.read_bytes() + b"\n")
            checked = validate_fixture(destination)
            self.assertEqual(checked["status"], "FIXTURE_INVALID")
            self.assertTrue(any("fixture source drift" in item for item in checked["failures"]))


if __name__ == "__main__":
    unittest.main()
