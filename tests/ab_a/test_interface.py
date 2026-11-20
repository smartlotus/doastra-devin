import unittest

from research.ab_a import (
    AdoptionAction,
    CounterLedger,
    FixedAdoptionRule,
    GateFeatures,
    PlanBank,
    PlanSpec,
)


class InterfaceTests(unittest.TestCase):
    def setUp(self):
        self.old = PlanSpec("old", 10, 10, ((1.0, 1.0), (2.0, 2.0), (3.0, 3.0)), "policy-a")
        self.new = PlanSpec("new", 11, 12, ((9.0, 9.0), (8.0, 8.0), (7.0, 7.0)), "policy-a")

    def test_time_aligned_old_lane_is_selected(self):
        bank = PlanBank()
        bank.add(self.old)
        bank.add(self.new)
        selection = bank.resolve(old_plan_id="old", new_plan_id="new", control=12, adoption=AdoptionAction.CONTINUE)
        self.assertEqual(selection.reason, "CONTINUE_ALIGNED_OLD")
        self.assertEqual(selection.lane, 2)
        self.assertEqual(selection.action, (3.0, 3.0))

    def test_new_plan_forced_when_old_is_expired(self):
        bank = PlanBank()
        bank.add(self.old)
        bank.add(self.new)
        selection = bank.resolve(old_plan_id="old", new_plan_id="new", control=13, adoption=AdoptionAction.CONTINUE)
        self.assertEqual(selection.reason, "FORCED_NO_LEGAL_OLD")
        self.assertEqual(selection.action, (7.0, 7.0))

    def test_expired_plan_cannot_repeat_final_action(self):
        with self.assertRaises(ValueError):
            self.old.action_at(13)

    def test_duplicate_plan_identity_is_rejected(self):
        bank = PlanBank()
        bank.add(self.old)
        with self.assertRaises(ValueError):
            bank.add(self.old)

    def test_gate_features_have_no_outcome_truth(self):
        features = GateFeatures(
            control=12,
            rgb_history_hash="rgb",
            proprioception=(0.1, 0.2),
            executed_history_hash="actions",
            old_plan_id="old",
            new_plan_id="new",
            old_age=2,
            old_remaining=1,
            aligned_action_delta_l2=0.4,
        )
        self.assertEqual(FixedAdoptionRule(AdoptionAction.REPLACE).decide(features), AdoptionAction.REPLACE)
        self.assertFalse(hasattr(features, "success"))

    def test_ledger_keeps_shadow_queries_separate(self):
        ledger = CounterLedger()
        ledger.record_query()
        ledger.record_query(shadow=True)
        ledger.record_control()
        ledger.record_adoption(replaced=True, forced=True)
        self.assertEqual(ledger.snapshot(), {
            "query_count": 1,
            "shadow_query_count": 1,
            "control_count": 1,
            "continue_count": 0,
            "replace_count": 1,
            "forced_count": 1,
            "invalid_count": 0,
            "timeout_count": 0,
            "stop_request_count": 0,
        })


if __name__ == "__main__":
    unittest.main()
