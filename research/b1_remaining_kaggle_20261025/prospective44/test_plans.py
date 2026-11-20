import json
import tempfile
import unittest
from pathlib import Path

from .plans import generate, validate


class PreparationPlanTests(unittest.TestCase):
    def test_generates_44_source_closed_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plans.json"
            value = generate(output=path)
            self.assertEqual(validate(value), 44)
            self.assertEqual(value["generated_notebooks"], 0)
            self.assertEqual(sum(p["status"] == "PLAN_ONLY_ARTIFACT_NOT_GENERATED" for p in value["plans"]), 43)

    def test_plan_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            value = generate(output=Path(tmp) / "plans.json")
            value["plans"][1]["output"]["overwrite_allowed"] = True
            with self.assertRaises(ValueError):
                validate(value)

    def test_existing_plan_refuses_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plans.json"; generate(output=path)
            with self.assertRaises(FileExistsError):
                generate(output=path)


if __name__ == "__main__":
    unittest.main()
