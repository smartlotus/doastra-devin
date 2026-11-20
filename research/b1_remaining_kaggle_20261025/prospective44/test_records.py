import copy
import json
import tempfile
import unittest
from pathlib import Path

from .manifest import generate
from .records import generate_records, validate_records


class ProspectiveRecordTests(unittest.TestCase):
    def test_materializes_and_validates_one_record_per_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            generate(output=manifest)
            records = root / "records"
            generate_records(manifest, records)
            self.assertEqual(validate_records(manifest, records), 44)
            self.assertFalse(json.loads((records / "UNIT_001.json").read_text())["provider_submission_allowed"])

    def test_record_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = root / "manifest.json"; generate(output=manifest)
            records = root / "records"; generate_records(manifest, records)
            path = records / "UNIT_012.json"; value = json.loads(path.read_text())
            value["descriptor"]["index"] = 999; path.write_text(json.dumps(value))
            with self.assertRaises(ValueError):
                validate_records(manifest, records)

    def test_existing_record_directory_refuses_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = root / "manifest.json"; generate(output=manifest)
            records = root / "records"; generate_records(manifest, records)
            with self.assertRaises(FileExistsError):
                generate_records(manifest, records)


if __name__ == "__main__":
    unittest.main()
