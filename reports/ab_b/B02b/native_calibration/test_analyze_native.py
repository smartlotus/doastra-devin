"""Counterexamples for the independent core and actual producer ABI."""
import copy
from pathlib import Path
import unittest
import analyze_native as a


class AuditFixtures(unittest.TestCase):
    def matrix(self):
        models = [dict(id=f"{v}-{s}", seed=s, variant=v) for s in a.SEEDS for v in ("parent", "lower_rate")]
        roots = [dict(id=f"r{i}", reset_seed=100+i) for i in range(6)]
        rows = [dict(endpoint_id=m["id"], evaluation_root_id=r["id"],
                     status="SUCCESS" if m["variant"] == "lower_rate" and i < 3 else "TIMEOUT")
                for m in models for i,r in enumerate(roots)]
        return models, roots, rows

    def test_all24_denominator_two_seeds_share_six_roots(self):
        models, roots, rows = self.matrix()
        result = a.paired_gate(models, roots, rows)
        self.assertEqual(result["decision"], "NATIVE_CALIBRATION_DEVELOPMENT_GAIN")
        self.assertEqual(result["physical_root_units"], 6)
        self.assertEqual(result["observed_cells"], 24)
        # A missing success can change the floor even though the gain is positive.
        rows.pop(next(i for i,r in enumerate(rows) if r["endpoint_id"].startswith("lower_rate") and r["status"] == "SUCCESS"))
        self.assertEqual(a.paired_gate(models, roots, rows)["decision"], "INCOMPLETE_OR_INELIGIBLE")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            a.paired_gate(models, roots, rows+[rows[0]])

    def test_sentinel_rejects_observer_effect_and_keeps_all12_controls(self):
        first = dict(observer_enabled=False, status="COMPLETE", physical_root_sha256="1"*64,
                     steps=[dict(step=i, action=[.23,0.], observation_sha256="2"*64, integration_sha256="3"*64)
                            for i in range(1,13)])
        second = copy.deepcopy(first)
        second["observer_enabled"] = True
        self.assertTrue(a.sentinel_branches(first, second)["exact_actions_observations_integration"])
        second["steps"][3]["action"][0] += .01
        with self.assertRaisesRegex(ValueError, "changes"):
            a.sentinel_branches(first, second)
        second["steps"].pop()
        with self.assertRaisesRegex(ValueError, "exactly12"):
            a.sentinel_branches(first, second)

    def test_actual_model_receipt_uses_endpoint_id_and_full_fit_pins(self):
        import native_entry
        _, manifest = native_entry.models_manifest()
        models = [m for s in manifest["sources"] for m in s["models"]]
        rows = [dict(endpoint_id=m["id"], batch_size=1, source="historical_frames", cached_action_sha256="4"*64,
                     serving_action_sha256="4"*64, max_abs_action_difference_m=0.) for m in models]
        self.assertTrue(a.batch1_parity(rows, {m["id"] for m in models})["exact"])
        rows[0]["batch_size"] = 16
        with self.assertRaisesRegex(ValueError, "batch1"):
            a.batch1_parity(rows, {m["id"] for m in models})
        # Envelope refusal stays a legitimate policy outcome; a technical error cannot pass.
        prefixes = [dict(endpoint_id=m["id"], controls=0, classification="POLICY_OUTCOME",
                         status="ACTION_OUT_OF_ENVELOPE", error=None) for m in models]
        self.assertTrue(a.qualification_prefixes(prefixes, {m["id"] for m in models})["qualification_eligible"])
        prefixes[0].update(classification="ERROR", status="TECHNICAL_UNKNOWN", error={"type":"Fixture"})
        self.assertFalse(a.qualification_prefixes(prefixes, {m["id"] for m in models})["qualification_eligible"])


if __name__ == "__main__":
    unittest.main()
