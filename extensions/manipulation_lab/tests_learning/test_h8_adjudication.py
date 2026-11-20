"""Adjudication primitive tests (synthetic fixtures only; no training, no IO).

Covers the 20260926 adjudication plan's required behaviors: 2/2 cannot pass a
3-target primary endpoint; 3 delivered all-passing is required; a test pass
with a validation failure still fails; missing analyses are pending, not
scientific failures; duplicate log events do not double count; technical exits
are never plateau; malformed windows are rejected; pool exhaustion is terminal;
resumed runs keep their denominators.
"""
import unittest

from manipulation_lab import adjudication as adj


def make_candidate(seed, **changes):
    base = {"seed": seed, "screening_status": adj.SCREEN_COMPLETED,
            "window_mean": 0.30, "delivered": True,
            "validation_dx_amplitude": 0.30, "validation_dx_mae": 0.10,
            "test_dx_amplitude": 0.30, "test_dx_mae": 0.10,
            "lifted_count": 2, "home_successes": 0, "home_attempts": 4}
    base.update(changes)
    return base


class PlateauWindowTests(unittest.TestCase):
    def test_exact_window_is_accepted(self):
        rows = [{"step": s, "loss": 0.5} for s in range(751, 1001)]
        self.assertAlmostEqual(adj.plateau_window_mean(rows), 0.5)

    def test_missing_step_is_rejected(self):
        rows = [{"step": s, "loss": 0.5} for s in range(751, 1001) if s != 900]
        with self.assertRaisesRegex(ValueError, "window steps missing"):
            adj.plateau_window_mean(rows)

    def test_duplicate_step_is_rejected(self):
        rows = [{"step": s, "loss": 0.5} for s in range(751, 1001)]
        rows.append({"step": 900, "loss": 0.5})
        with self.assertRaisesRegex(ValueError, "duplicate step"):
            adj.plateau_window_mean(rows)

    def test_step_outside_window_is_rejected(self):
        rows = [{"step": s, "loss": 0.5} for s in range(751, 1002)]
        with self.assertRaisesRegex(ValueError, "outside window"):
            adj.plateau_window_mean(rows)

    def test_nonfinite_loss_is_rejected(self):
        rows = [{"step": s, "loss": 0.5} for s in range(751, 1001)]
        rows[10]["loss"] = float("nan")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            adj.plateau_window_mean(rows)

    def test_threshold_classification(self):
        self.assertEqual(adj.screen_verdict(0.519), "plateau")
        self.assertEqual(adj.screen_verdict(0.40), "continue")
        self.assertEqual(adj.screen_verdict(0.298), "continue")
        with self.assertRaises(ValueError):
            adj.screen_verdict(None)


class AttemptMergeTests(unittest.TestCase):
    def test_identical_events_collapse_but_count_occurrences(self):
        events = [{"seed": 879221, "event": "screened", "run": "r1"},
                  {"seed": 879221, "event": "screened", "run": "r1"}]
        merged = adj.merge_attempts(events)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["occurrences"], 2)

    def test_distinct_events_are_kept(self):
        events = [{"seed": 879221, "event": "screened", "run": "r1"},
                  {"seed": 879221, "event": "delivered", "run": "r1"},
                  {"seed": 879251, "event": "screened", "run": "r2"}]
        self.assertEqual(len(adj.merge_attempts(events)), 3)


class ScreeningStatusTests(unittest.TestCase):
    def test_technical_exit_is_never_plateau(self):
        candidate = {"status": None, "technical_exit": True, "paused_at": None}
        self.assertEqual(adj.candidate_screening_status(candidate), adj.SCREEN_TECHNICAL_EXIT)

    def test_budget_overrun_is_infrastructure_abort(self):
        candidate = {"status": "BUDGET_OVERRUN", "paused_at": None}
        self.assertEqual(adj.candidate_screening_status(candidate), adj.SCREEN_INFRA_ABORT)

    def test_completed_pause_at_1000(self):
        candidate = {"status": "PAUSED", "paused_at": 1000}
        self.assertEqual(adj.candidate_screening_status(candidate), adj.SCREEN_COMPLETED)

    def test_early_pause_is_not_completed(self):
        candidate = {"status": "PAUSED", "paused_at": 400}
        self.assertEqual(adj.candidate_screening_status(candidate), adj.SCREEN_NOT_STARTED)


class AdjudicationTests(unittest.TestCase):
    def test_two_of_two_cannot_pass_a_three_target(self):
        ledger = {"candidates": [
            make_candidate(879221),
            make_candidate(879251),
            make_candidate(879211, delivered=False, screening_status=adj.SCREEN_COMPLETED,
                           window_mean=0.519, validation_dx_amplitude=None, validation_dx_mae=None,
                           test_dx_amplitude=None, test_dx_mae=None, lifted_count=0,
                           home_successes=0, home_attempts=0),
            make_candidate(879231, delivered=False, screening_status=adj.SCREEN_COMPLETED,
                           window_mean=0.408, validation_dx_amplitude=None, validation_dx_mae=None,
                           test_dx_amplitude=None, test_dx_mae=None, lifted_count=0,
                           home_successes=0, home_attempts=0),
            make_candidate(879241, delivered=False, screening_status=adj.SCREEN_COMPLETED,
                           window_mean=0.474, validation_dx_amplitude=None, validation_dx_mae=None,
                           test_dx_amplitude=None, test_dx_mae=None, lifted_count=0,
                           home_successes=0, home_attempts=0),
            make_candidate(879201, delivered=False, screening_status=adj.SCREEN_INFRA_ABORT,
                           status="BUDGET_OVERRUN", window_mean=None, validation_dx_amplitude=None,
                           validation_dx_mae=None, test_dx_amplitude=None, test_dx_mae=None,
                           lifted_count=0, home_successes=0, home_attempts=0),
        ]}
        verdict = adj.adjudicate(ledger)
        self.assertFalse(verdict["primary_endpoint_met"])
        self.assertEqual(verdict["scientific_status"], "preregistered_target_not_met")
        self.assertEqual(verdict["delivered_complete"], 2)
        self.assertEqual(verdict["delivered_validation_passes"], 2)
        self.assertEqual(verdict["pool_exhausted"], True)
        self.assertEqual(verdict["screened_out_final_outcomes"], "unobserved")

    def test_three_delivered_all_passing_validation_is_required(self):
        candidates = [make_candidate(seed) for seed in (1, 2, 3)]
        candidates += [make_candidate(seed, delivered=False, validation_dx_amplitude=None,
                                      validation_dx_mae=None, test_dx_amplitude=None,
                                      test_dx_mae=None, lifted_count=0, home_successes=0,
                                      home_attempts=0, window_mean=0.5,
                                      screening_status=adj.SCREEN_NOT_STARTED)
                       for seed in (4, 5, 6)]
        verdict = adj.adjudicate({"candidates": candidates})
        self.assertTrue(verdict["primary_endpoint_met"])
        self.assertEqual(verdict["scientific_status"], "preregistered_target_met")

    def test_test_partition_pass_with_validation_failure_still_fails(self):
        candidates = [make_candidate(1, validation_dx_amplitude=0.10),
                      make_candidate(2, validation_dx_amplitude=0.10),
                      make_candidate(3, validation_dx_amplitude=0.10)]
        candidates += [make_candidate(seed, delivered=False, validation_dx_amplitude=None,
                                      validation_dx_mae=None, test_dx_amplitude=None,
                                      test_dx_mae=None, lifted_count=0, home_successes=0,
                                      home_attempts=0, window_mean=0.5,
                                      screening_status=adj.SCREEN_NOT_STARTED)
                       for seed in (4, 5, 6)]
        verdict = adj.adjudicate({"candidates": candidates})
        self.assertFalse(verdict["primary_endpoint_met"])
        self.assertEqual(verdict["delivered_validation_passes"], 0)

    def test_missing_analysis_is_pending_not_scientific_failure(self):
        candidates = [make_candidate(seed, validation_dx_amplitude=None, validation_dx_mae=None,
                                     test_dx_amplitude=None, test_dx_mae=None)
                      for seed in (1, 2)]
        candidates.append(make_candidate(3, delivered=False, validation_dx_amplitude=None,
                                         validation_dx_mae=None, test_dx_amplitude=None,
                                         test_dx_mae=None, lifted_count=0, home_successes=0,
                                         home_attempts=0, window_mean=0.5,
                                         screening_status=adj.SCREEN_NOT_STARTED))
        candidates += [make_candidate(seed, delivered=False, validation_dx_amplitude=None,
                                      validation_dx_mae=None, test_dx_amplitude=None,
                                      test_dx_mae=None, lifted_count=0, home_successes=0,
                                      home_attempts=0, window_mean=0.5,
                                      screening_status=adj.SCREEN_NOT_STARTED)
                       for seed in (4, 5, 6)]
        verdict = adj.adjudicate({"candidates": candidates})
        self.assertFalse(verdict["primary_endpoint_met"])
        self.assertEqual(verdict["scientific_status"], "pending_analysis")
        self.assertEqual(sorted(verdict["pending_analysis_seeds"]), [1, 2])

    def test_pool_exhaustion_is_terminal_and_does_not_expand(self):
        candidates = [make_candidate(seed, delivered=False, window_mean=0.5,
                                     screening_status=adj.SCREEN_COMPLETED,
                                     validation_dx_amplitude=None, validation_dx_mae=None,
                                     test_dx_amplitude=None, test_dx_mae=None, lifted_count=0,
                                     home_successes=0, home_attempts=0)
                      for seed in range(6)]
        verdict = adj.adjudicate({"candidates": candidates})
        self.assertTrue(verdict["pool_exhausted"])
        self.assertEqual(verdict["delivered_complete"], 0)
        self.assertEqual(verdict["candidate_pool_size"], 6)

    def test_resume_keeps_denominators_and_costs(self):
        first = adj.adjudicate({"candidates": [make_candidate(1, home_attempts=4, home_successes=0)]})
        merged_ledger = {"candidates": [make_candidate(1, home_attempts=4, home_successes=0),
                                        make_candidate(2)]}
        second = adj.adjudicate(merged_ledger)
        self.assertEqual(first["full_task_attempts"], 4)
        self.assertEqual(second["full_task_attempts"], 8)
        self.assertEqual(second["candidate_pool_size"], 2)

    def test_unknown_schema_shape_is_rejected(self):
        with self.assertRaises((KeyError, TypeError)):
            adj.adjudicate({"candidates": [{"seed": 1}]})


if __name__ == "__main__":
    unittest.main()
