import math
import unittest

from manipulation_lab.budget import BudgetSession, budget_contract, recover_budget_state


class FakeClocks:
    def __init__(self, *, monotonic=0.0, wall=1000.0):
        self.monotonic = monotonic
        self.wall = wall

    def advance(self, seconds):
        self.monotonic += seconds
        self.wall += seconds


def contract(cap=100):
    return budget_contract({
        "budget_contract_version": 2,
        "max_seconds": cap,
        "initialization_reserve_seconds": 15.0,
        "step_admission_reserve_seconds": 20.0,
        "finalization_reserve_seconds": 10.0,
    })


class TrainingBudgetTests(unittest.TestCase):
    def test_update_admission_stops_before_reserved_finalization_and_reports_real_overrun(self):
        clocks = FakeClocks()
        session = BudgetSession(contract(), monotonic_clock=lambda: clocks.monotonic,
                                wall_clock=lambda: clocks.wall, run_started_at_epoch=1000)
        self.assertTrue(session.can_initialize())
        clocks.advance(69.9)
        self.assertTrue(session.can_start_update())
        clocks.advance(0.1)
        self.assertFalse(session.can_start_update())
        clocks.advance(31.0)
        self.assertEqual(session.elapsed(), 101.0)
        self.assertEqual(session.remaining(), -1.0)
        self.assertEqual(session.freeze(), 101.0)
        clocks.advance(300)
        self.assertEqual(session.elapsed(), 101.0)
        self.assertEqual(session.snapshot(status="BUDGET_OVERRUN")["wall_seconds"], 401.0)

    def test_two_clean_pauses_exclude_wait_from_active_time(self):
        rules = contract()
        clocks = FakeClocks()
        first = BudgetSession(rules, monotonic_clock=lambda: clocks.monotonic,
                              wall_clock=lambda: clocks.wall, run_started_at_epoch=1000)
        clocks.advance(8)
        prior = first.snapshot(status="PAUSED")
        prior["sessions"] = [{"status": "PAUSED"}]
        prior["budget_events"] = []
        clocks.wall += 500
        resumed = recover_budget_state(prior, rules, durable_active_seconds=8,
                                       now_epoch=clocks.wall)
        second = BudgetSession(rules, prior_active_seconds=resumed["prior_active_seconds"],
                               run_started_at_epoch=resumed["run_started_at_epoch"],
                               stage_seconds=resumed["stage_seconds"],
                               monotonic_clock=lambda: clocks.monotonic,
                               wall_clock=lambda: clocks.wall)
        self.assertEqual(second.elapsed(), 8)
        self.assertEqual(second.snapshot(status="RUNNING")["wall_seconds"], 508)
        clocks.advance(7)
        second_pause = second.snapshot(status="PAUSED")
        second_pause["sessions"] = [{"status": "PAUSED"}, {"status": "PAUSED"}]
        second_pause["budget_events"] = []
        clocks.wall += 400
        third_base = recover_budget_state(second_pause, rules, durable_active_seconds=15,
                                          now_epoch=clocks.wall)
        third = BudgetSession(rules, prior_active_seconds=third_base["prior_active_seconds"],
                              run_started_at_epoch=third_base["run_started_at_epoch"],
                              monotonic_clock=lambda: clocks.monotonic,
                              wall_clock=lambda: clocks.wall)
        clocks.advance(5)
        self.assertEqual(third.elapsed(), 20)
        self.assertEqual(third.snapshot(status="RUNNING")["wall_seconds"], 920)

    def test_interrupted_worker_uses_conservative_upper_bound(self):
        rules = contract()
        clocks = FakeClocks()
        session = BudgetSession(rules, monotonic_clock=lambda: clocks.monotonic,
                                wall_clock=lambda: clocks.wall, run_started_at_epoch=1000)
        clocks.advance(10)
        ledger = session.snapshot(status="RUNNING")
        ledger["sessions"] = [{"status": "RUNNING"}]
        ledger["budget_events"] = []
        result = recover_budget_state(
            ledger, rules, durable_active_seconds=12,
            progress={"status": "RUNNING", "updated_at": 1012}, now_epoch=1020)
        self.assertEqual(result["prior_active_seconds"], 20)
        self.assertEqual(result["recovery_gap_upper_bound_seconds"], 8)
        self.assertEqual(result["stage_seconds"]["unattributed_recovery_upper_bound"], 10)
        self.assertEqual(result["sessions"][-1]["status"], "INTERRUPTED_RECOVERED_WITH_UPPER_BOUND")

    def test_missing_or_nonfinite_ledger_fields_and_unknown_versions_fail_closed(self):
        rules = contract()
        clocks = FakeClocks()
        session = BudgetSession(rules, monotonic_clock=lambda: clocks.monotonic,
                                wall_clock=lambda: clocks.wall)
        ledger = session.snapshot(status="PAUSED")
        ledger["sessions"] = [{"status": "PAUSED"}]
        ledger["budget_events"] = []
        for corrupt in (
            {**ledger, "active_total_seconds": float("nan")},
            {**ledger, "stage_seconds": None},
            {**ledger, "unattributed_active_seconds": -1},
            {**ledger, "accounted_active_stage_seconds": 1},
            {**ledger, "budget_contract_version": 3},
            {**ledger, "budget_contract": {**rules, "version": 3}},
            {key: value for key, value in ledger.items() if key != "sessions"},
        ):
            with self.subTest(corrupt=corrupt), self.assertRaises(ValueError):
                recover_budget_state(corrupt, rules, durable_active_seconds=0, now_epoch=1000)
        with self.assertRaisesRegex(ValueError, "version"):
            budget_contract({"budget_contract_version": 3, "max_seconds": 100})


if __name__ == "__main__":
    unittest.main()
