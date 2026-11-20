import copy
import tempfile
import unittest
from pathlib import Path

from .manifest import generate, validate


class ProspectiveManifestTests(unittest.TestCase):
    def test_generates_all_units_without_overwriting_frozen_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = generate(output=Path(tmp) / "manifest.json")
            self.assertEqual(len(result["units"]), 44)
            self.assertEqual(result["units"][0]["preparation_status"], "EXISTING_INITIAL0_BINDING")
            self.assertEqual(result["units"][1]["preparation_status"], "DESCRIPTOR_ONLY_NOT_PREPARED")
            self.assertFalse(result["provider_submission_allowed"])
            self.assertEqual(result["campaign"]["required_seconds"], 105600)
            validate(result)

    def test_fresh_model_boundaries_have_no_predecessor(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = generate(output=Path(tmp) / "manifest.json")
            self.assertEqual([d["index"] for d in result["units"] if d["predecessor"] is None], [0, 11, 22, 33])

    def test_digest_rejects_descriptor_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = generate(output=Path(tmp) / "manifest.json")
            altered = copy.deepcopy(result)
            altered["units"][12]["predecessor"]["unit_id"] = "wrong"
            with self.assertRaises(ValueError):
                validate(altered)

    def test_existing_output_refuses_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            generate(output=path)
            with self.assertRaises(FileExistsError):
                generate(output=path)


if __name__ == "__main__":
    unittest.main()
