import json
import tempfile
import unittest
from pathlib import Path

from .source_readiness import DEFAULT_FREEZE, DEFAULT_PACKET, validate


class SourceReadinessTests(unittest.TestCase):
    def test_current_packet_reports_offline_blockers_without_admission(self):
        result = validate()
        self.assertEqual(result["status"], "OFFLINE_SOURCE_CLOSURE_BLOCKED")
        self.assertFalse(result["cloud_admission"])
        self.assertEqual(result["provider_calls"], 0)
        self.assertTrue(any("current source freeze" in item for item in result["failures"]))

    def test_missing_packet_member_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            packet = Path(directory) / "packet"
            packet.mkdir()
            for name in ("SUFFIX_PREPARED.json",):
                (packet / name).write_text((DEFAULT_PACKET / name).read_text(encoding="utf-8"), encoding="utf-8")
            cold = packet / "cold"
            cold.mkdir()
            closure = json.loads((DEFAULT_PACKET / "cold/SOURCE_CLOSURE.json").read_text(encoding="utf-8"))
            (cold / "SOURCE_CLOSURE.json").write_text(json.dumps(closure), encoding="utf-8")
            result = validate(packet=packet, freeze=DEFAULT_FREEZE)
            self.assertTrue(any("SOURCE_PACKET.tar is missing" in item for item in result["failures"]))
            self.assertFalse(result["deployment_ready"])


if __name__ == "__main__":
    unittest.main()
