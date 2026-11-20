"""Targeted tests for the G00 read-only RC0 gate audit.

Covers: every frozen gate field is consumed; an unknown gate field rejects;
negative-injection cases (one negative seed, one missing cell, budget overrun)
can never produce a full-gate pass; both each_seed semantics compute their own
documented numbers while the module itself binds neither; the recompute matches
the arithmetic transcribed in plans/20261002_goal_reset/ARITHMETIC_RECHECK.json.
All fixtures are synthetic temp directories - no historical run is touched.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import rc0_gate_audit as audit_mod  # noqa: E402

#: Success counts transcribed from the frozen ANALYSIS.json (each cell n=50) and
#: independently re-checked in plans/20261002_goal_reset/ARITHMETIC_RECHECK.json.
SUCCESS = {
    ("queue_a", "ABS", 4421): {"home": 29, "joint_x_m020": 17, "joint_x_p020": 17,
                               "joint_y_m020": 23, "joint_y_p020": 17},
    ("queue_a", "ABS", 4422): {"home": 28, "joint_x_m020": 20, "joint_x_p020": 17,
                               "joint_y_m020": 23, "joint_y_p020": 14},
    ("queue_a", "EE_REL", 4421): {"home": 27, "joint_x_m020": 19, "joint_x_p020": 22,
                                  "joint_y_m020": 28, "joint_y_p020": 26},
    ("queue_a", "EE_REL", 4422): {"home": 26, "joint_x_m020": 23, "joint_x_p020": 21,
                                  "joint_y_m020": 21, "joint_y_p020": 25},
    ("queue_b", "ABS", 4421): {"home": 15, "joint_x_m020": 12, "joint_x_p020": 15,
                               "joint_y_m020": 13, "joint_y_p020": 13},
    ("queue_b", "ABS", 4422): {"home": 15, "joint_x_m020": 11, "joint_x_p020": 11,
                               "joint_y_m020": 9, "joint_y_p020": 12},
    ("queue_b", "EE_REL", 4421): {"home": 17, "joint_x_m020": 10, "joint_x_p020": 14,
                                  "joint_y_m020": 13, "joint_y_p020": 9},
    ("queue_b", "EE_REL", 4422): {"home": 19, "joint_x_m020": 20, "joint_x_p020": 11,
                                  "joint_y_m020": 18, "joint_y_p020": 14},
}
PER_COHORT_SEED_DG = {"queue_a": [10.5, 8.0], "queue_b": [-3.5, 10.0]}
CROSS_COHORT_SEED_MEAN_DG = {"4421": 3.5, "4422": 9.0}


def frozen_gate():
    return {
        "cap_hours": 15.0,
        "mean_dG_min_pp": 5.0,
        "mean_dH_min_pp": 0.0,
        "min_common_valid_per_cell": 40,
        "require_each_cohort_mean_dG_positive": True,
        "require_each_seed_dG_positive": True,
        "unit": "percentage points",
        "note": "investment gate, not a significance test",
    }


def frozen_cfg():
    windows = []
    base = 152000
    for cohort in ("queue_a", "queue_b"):
        for seed in (4421, 4422):
            windows.append({"cohort": cohort, "optimizer_seed": seed,
                            "seed_base": base, "seed_pair": len(windows) + 1, "count": 50})
            base += 50
    return {
        "protocol": "L1_RC0_COHORT_REPLICATION_V2",
        "arms": ["ABS", "EE_REL"],
        "cohorts": ["queue_a", "queue_b"],
        "evaluation": {
            "conditions": ["home", "joint_x_m020", "joint_x_p020",
                           "joint_y_m020", "joint_y_p020"],
            "windows": windows,
        },
        "gate": frozen_gate(),
    }


def build_run(root, cfg, successes=None, drop_cells=(), valid=50):
    successes = successes or SUCCESS
    run = root / "run"
    for window in cfg["evaluation"]["windows"]:
        train = run / f"train_{window['cohort']}_ABS_seed{window['optimizer_seed']}"
        train.mkdir(parents=True)
        (train / "elapsed.json").write_text(json.dumps({"seconds": 1500.0}),
                                            encoding="utf-8")
    for window in cfg["evaluation"]["windows"]:
        for arm in cfg["arms"]:
            for condition in cfg["evaluation"]["conditions"]:
                member = (window["cohort"], arm, window["optimizer_seed"], condition)
                if member in drop_cells:
                    continue
                cell = run / f"eval_{window['cohort']}_{arm}_seed{window['optimizer_seed']}_{condition}"
                cell.mkdir(parents=True)
                (cell / "elapsed.json").write_text(json.dumps({"seconds": 300.0}),
                                                   encoding="utf-8")
                (cell / "gate.json").write_text(json.dumps({
                    "verdict": "PASS", "expected": valid, "observed": valid,
                    "successes": successes[(window["cohort"], arm,
                                            window["optimizer_seed"])][condition],
                    "valid": valid,
                    "cell": f"{window['cohort']}_{arm}_{window['optimizer_seed']}_{condition}",
                    "excluded_reset_seeds": [],
                }), encoding="utf-8")
    return run


def stats_and_rates(run, cfg):
    rates, incomplete = audit_mod.read_cell_gates(run, cfg)
    return audit_mod.recompute(rates, cfg), rates, incomplete


class RecomputeMatchesArithmeticRecheck(unittest.TestCase):
    def test_all_registered_statistics_match_the_transcribed_arithmetic(self):
        cfg = frozen_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg)
            stats, rates, incomplete = stats_and_rates(run, cfg)
        self.assertEqual(incomplete, [])
        self.assertEqual(len(rates), 40)
        self.assertAlmostEqual(stats["primary_mean_dG_pp"], 6.25, places=9)
        self.assertAlmostEqual(stats["primary_mean_dH_pp"], 1.0, places=9)
        for cohort, expected in PER_COHORT_SEED_DG.items():
            for got, want in zip(stats["per_cohort_seed_dG_pp"][cohort], expected):
                self.assertAlmostEqual(got, want, places=9)
        self.assertAlmostEqual(
            stats["per_seed_mean_across_cohorts_dG_pp"]["4421"], 3.5, places=9)
        self.assertAlmostEqual(
            stats["per_seed_mean_across_cohorts_dG_pp"]["4422"], 9.0, places=9)
        self.assertAlmostEqual(stats["cohorts"]["queue_a"]["mean_dG_pp"], 9.25, places=9)
        self.assertAlmostEqual(stats["cohorts"]["queue_b"]["mean_dG_pp"], 3.25, places=9)
        self.assertAlmostEqual(stats["cohorts"]["queue_a"]["mean_dH_pp"], -4.0, places=9)
        self.assertAlmostEqual(stats["cohorts"]["queue_b"]["mean_dH_pp"], 6.0, places=9)


class EveryFrozenFieldIsConsumed(unittest.TestCase):
    def test_full_gate_fails_only_on_the_seed_field_under_bound_semantics(self):
        cfg = frozen_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg)
            stats, rates, _ = stats_and_rates(run, cfg)
            result = audit_mod.evaluate_gate(frozen_gate(), stats, rates, 7.2,
                                             "per_cohort_seed")
        self.assertEqual([f["field"] for f in result["field_results"]],
                         sorted(audit_mod.EVALUATED_GATE_FIELDS))
        self.assertEqual(result["unknown_gate_fields"], [])
        self.assertTrue(result["descriptive_fields_recorded"], ["note", "unit"])
        passed = {f["field"]: f["passed"] for f in result["field_results"]}
        for field in ("cap_hours", "mean_dG_min_pp", "mean_dH_min_pp",
                      "min_common_valid_per_cell", "require_each_cohort_mean_dG_positive"):
            self.assertTrue(passed[field], field)
        self.assertFalse(passed["require_each_seed_dG_positive"])
        self.assertFalse(result["full_gate_pass"])

    def test_unknown_gate_field_rejects_rather_than_ignores(self):
        cfg = frozen_cfg()
        gate = frozen_gate()
        gate["require_something_new_invented_after_results"] = True
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg)
            stats, rates, _ = stats_and_rates(run, cfg)
            result = audit_mod.evaluate_gate(gate, stats, rates, 7.2, "per_cohort_seed")
        self.assertIn("require_something_new_invented_after_results",
                      result["unknown_gate_fields"])
        self.assertFalse(result["full_gate_pass"])

    def test_binding_an_unbound_semantics_is_an_error(self):
        with self.assertRaises(ValueError):
            audit_mod.evaluate_gate(frozen_gate(), {}, {}, 1.0, "whatever_looks_favorable")


class BothSeedSemanticsAreComputedButNeitherIsBound(unittest.TestCase):
    def test_per_cohort_seed_semantics_reports_the_four_registered_values(self):
        cfg = frozen_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg)
            stats, rates, _ = stats_and_rates(run, cfg)
            result = audit_mod.evaluate_gate(frozen_gate(), stats, rates, 7.2,
                                             "per_cohort_seed")
        field = next(f for f in result["field_results"]
                     if f["field"] == "require_each_seed_dG_positive")
        self.assertEqual(list(field["observed"]), list(PER_COHORT_SEED_DG))
        for (cohort, got), want in zip(field["observed"].items(), PER_COHORT_SEED_DG.items()):
            self.assertEqual(cohort, want[0])
            for g, w in zip(got, want[1]):
                self.assertAlmostEqual(g, w, places=9)
        self.assertFalse(field["passed"])

    def test_cross_cohort_seed_mean_semantics_reports_the_two_averages(self):
        cfg = frozen_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg)
            stats, rates, _ = stats_and_rates(run, cfg)
            result = audit_mod.evaluate_gate(frozen_gate(), stats, rates, 7.2,
                                             "cross_cohort_seed_mean")
        field = next(f for f in result["field_results"]
                     if f["field"] == "require_each_seed_dG_positive")
        self.assertEqual(list(field["observed"]), list(CROSS_COHORT_SEED_MEAN_DG))
        for seed, want in CROSS_COHORT_SEED_MEAN_DG.items():
            self.assertAlmostEqual(field["observed"][seed], want, places=9)
        self.assertTrue(field["passed"])
        # Even under the more favorable unregistered aggregation the audit does
        # not declare full compliance here: it stays a semantics probe, and the
        # verdict reconstruction under it is reported separately by the caller.


class NegativeInjectionsCanNeverPass(unittest.TestCase):
    def original_with_one_seed_negative(self):
        # Flip queue_b EE_REL 4421 shifted successes down so its seed dG < 0 by a
        # large margin; the cross-cohort average for 4421 also goes negative.
        s = copy.deepcopy(SUCCESS)
        for c in ("joint_x_m020", "joint_x_p020", "joint_y_m020", "joint_y_p020"):
            s[("queue_b", "EE_REL", 4421)][c] = 0
        return s

    def test_injected_negative_seed_fails_both_semantics(self):
        cfg = frozen_cfg()
        for semantics in audit_mod.EACH_SEED_SEMANTICS:
            with tempfile.TemporaryDirectory() as tmp:
                run = build_run(Path(tmp), cfg, successes=self.original_with_one_seed_negative())
                stats, rates, _ = stats_and_rates(run, cfg)
                result = audit_mod.evaluate_gate(frozen_gate(), stats, rates, 7.2, semantics)
            self.assertFalse(result["full_gate_pass"], semantics)

    def test_one_missing_cell_blocks_full_gate(self):
        cfg = frozen_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg,
                            drop_cells={("queue_a", "ABS", 4421, "joint_y_p020")})
            rates, incomplete = audit_mod.read_cell_gates(run, cfg)
            stats = audit_mod.recompute(rates, cfg)
            verdict = audit_mod.reconstructed_verdict(
                frozen_gate(), stats, rates, incomplete, 7.2, "per_cohort_seed")
        self.assertEqual(len(incomplete), 1)
        self.assertNotEqual(verdict, "POSITIVE_DEV_REPLICATION")

    def test_budget_overrun_fails_the_cap_field(self):
        cfg = frozen_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg)
            stats, rates, _ = stats_and_rates(run, cfg)
            result = audit_mod.evaluate_gate(frozen_gate(), stats, rates, 15.1,
                                             "per_cohort_seed")
        cap = next(f for f in result["field_results"] if f["field"] == "cap_hours")
        self.assertFalse(cap["passed"])
        self.assertFalse(result["full_gate_pass"])

    def test_missing_elapsed_ledger_is_unknown_not_zero(self):
        cfg = frozen_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg)
            (run / "train_queue_a_ABS_seed4421" / "elapsed.json").unlink()
            ledger = audit_mod.campaign_active_seconds(run, cfg)
        self.assertIn("train_queue_a_ABS_seed4421", ledger["unknown_ledger_jobs"])
        self.assertGreater(ledger["total_seconds"], 0.0)


class ReconstructedVerdict(unittest.TestCase):
    def test_real_numbers_reconstruct_to_close_replication_under_bound_semantics(self):
        cfg = frozen_cfg()
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg)
            stats, rates, incomplete = stats_and_rates(run, cfg)
            verdict = audit_mod.reconstructed_verdict(
                frozen_gate(), stats, rates, incomplete, 7.1037, "per_cohort_seed")
        self.assertEqual(verdict, "CLOSE_REPLICATION_AT_THIS_VERSION")

    def test_all_positive_fixture_reconstructs_to_positive(self):
        cfg = frozen_cfg()
        s = copy.deepcopy(SUCCESS)
        s[("queue_b", "EE_REL", 4421)] = {"home": 20, "joint_x_m020": 18,
                                          "joint_x_p020": 20, "joint_y_m020": 19,
                                          "joint_y_p020": 21}
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg, successes=s)
            stats, rates, incomplete = stats_and_rates(run, cfg)
            verdict = audit_mod.reconstructed_verdict(
                frozen_gate(), stats, rates, incomplete, 7.2, "per_cohort_seed")
        self.assertEqual(verdict, "POSITIVE_DEV_REPLICATION")

    def test_home_tradeoff_detected(self):
        cfg = frozen_cfg()
        s = copy.deepcopy(SUCCESS)
        # Keep shifted gains positive for every seed but push home below ABS everywhere.
        s[("queue_a", "EE_REL", 4421)]["home"] = 10
        s[("queue_a", "EE_REL", 4422)]["home"] = 10
        s[("queue_b", "EE_REL", 4421)]["home"] = 5
        s[("queue_b", "EE_REL", 4422)]["home"] = 5
        with tempfile.TemporaryDirectory() as tmp:
            run = build_run(Path(tmp), cfg, successes=s)
            stats, rates, incomplete = stats_and_rates(run, cfg)
            verdict = audit_mod.reconstructed_verdict(
                frozen_gate(), stats, rates, incomplete, 7.2, "per_cohort_seed")
        self.assertEqual(verdict, "OBSERVED_HOME_TRADEOFF")


if __name__ == "__main__":
    unittest.main()
