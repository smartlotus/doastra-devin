"""Reject dataset/runtime drift despite a recomputed deployment digest."""
import copy
from pathlib import Path
import unittest
from research.pusht_formal_act_20261024.portable_unit.manifest import digest, read
from research.pusht_formal_act_20261024.portable_unit.formal_identity import contract

ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    def test_current_source_contract(self):
        manifest = read(ROOT / "manifest.json")
        value = contract(ROOT, manifest)
        self.assertEqual(value["experiment"]["updates_per_model"], 5000)
        self.assertEqual(len(value["experiment"]["model_order"]), 4)
        self.assertEqual(manifest["status"], "SOURCE_PREPARED_HOST_ADMISSION_REQUIRED")

    def test_rehashed_deployment_cannot_change_scientific_inputs(self):
        for key in ("data", "stats", "episodes", "experiment", "runtime"):
            changed = read(ROOT / "manifest.json")
            changed[key] = {} if isinstance(changed[key], dict) else []
            changed["contract_id"] = digest({k:v for k,v in changed.items() if k != "contract_id"})
            with self.subTest(key=key), self.assertRaises(ValueError):
                contract(ROOT, changed)

    def test_rehashed_deployment_cannot_rebind_original_asset(self):
        changed = read(ROOT / "manifest.json")
        changed["assets"][0]["sha256"] = "0" * 64
        changed["contract_id"] = digest({k:v for k,v in changed.items() if k != "contract_id"})
        with self.assertRaisesRegex(ValueError, "original data asset"):
            contract(ROOT, changed)


if __name__ == "__main__":
    unittest.main()
