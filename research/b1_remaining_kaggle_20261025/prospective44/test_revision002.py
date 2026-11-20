import tempfile
import unittest
from pathlib import Path

from .revision002 import generate_manifest, generate_plans, validate_manifest
from .revision002 import BASE_MANIFEST, MANIFEST_OUTPUT, PLANS_OUTPUT
from research.pusht_formal_act_20261024.portable_unit.manifest import read, sha


class Revision002Tests(unittest.TestCase):
    def test_existing_revision_is_source_bound_and_incomplete(self):
        value = validate_manifest(MANIFEST_OUTPUT)
        self.assertEqual(value["unit_count"], 43)
        self.assertFalse(value["provider_submission_allowed"])
        self.assertFalse(value["formal_result"])
        self.assertEqual(value["source"]["base_manifest_sha256"], sha(BASE_MANIFEST))
        self.assertTrue(all(x["preparation_status"] == "PLAN_ONLY_ARTIFACT_NOT_GENERATED" for x in value["units"]))

    def test_plans_bind_each_remaining_unit(self):
        value = read(PLANS_OUTPUT)
        self.assertEqual(value["status"], "PLAN_ONLY_DESCRIPTOR_ONLY_NOT_LAUNCH_ADMISSION")
        self.assertEqual(len(value["plans"]), 43)
        self.assertEqual(value["generated_notebooks"], 0)
        self.assertFalse(value["provider_submission_allowed"])
        self.assertTrue(all(x["formal_result"] is False for x in value["plans"]))

    def test_generators_refuse_overwrite(self):
        with self.assertRaises(FileExistsError):
            generate_manifest(output=MANIFEST_OUTPUT)
        with self.assertRaises(FileExistsError):
            generate_plans(output=PLANS_OUTPUT)


if __name__ == "__main__":
    unittest.main()
