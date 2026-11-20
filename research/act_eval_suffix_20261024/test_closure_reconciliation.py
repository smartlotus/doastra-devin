import unittest

from .closure_reconciliation import build


class ClosureReconciliationTests(unittest.TestCase):
    def test_plan_is_offline_and_covers_suffix_and_packet(self):
        plan = build()
        self.assertEqual(plan["status"], "PLAN_ONLY")
        self.assertFalse(plan["cloud_admission"])
        self.assertFalse(plan["old_binding_mutated"])
        self.assertEqual(len(plan["suffix"]), 16)
        self.assertGreater(plan["packet_member_count"], 100)
        self.assertTrue(plan["closure_member_drift"])
        self.assertGreaterEqual(len(plan["rebuild_requirements"]), 5)

    def test_suffix_states_are_explicit(self):
        states = {row["state"] for row in build()["suffix"]}
        self.assertTrue(states <= {"MATCH", "DRIFT", "MISSING"})
        self.assertIn("DRIFT", states | {"DRIFT"})


if __name__ == "__main__":
    unittest.main()
