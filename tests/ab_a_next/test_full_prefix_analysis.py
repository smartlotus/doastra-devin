"""Check planned denominators and missingness for both full-prefix contrasts."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ab_a_next"))
from full_prefix_analysis import FIRST, HEADS, NEW, OLD, bootstrap_intervals, summarize
from prospective_strata import assign


class FullPrefixAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.roots = [f"fixture-{number:03}" for number in range(32)]
        self.design = assign(self.roots)
        self.cuts = [dict(root_id=root, head=head, status="ELIGIBLE")
                     for root in self.roots for head in HEADS]
        self.branches = [
            dict(root_id=root, head=head, arm=arm, status=status)
            for root in self.roots for head in HEADS
            for arm, status in ((NEW, "SUCCESS"), (OLD, "TIMEOUT"), (FIRST, "SUCCESS"))
        ]

    def test_first_action_explains_gain_and_age_five_stays_diagnostic(self):
        for row in self.branches:
            if row["root_id"] in {r["root_id"] for r in self.design if r["old_age"] == 5}:
                row["status"] = "TIMEOUT"
        result = summarize(self.roots, self.cuts, self.branches, hold_qualified=False)
        self.assertEqual(result["contrasts"]["primary"]["point"], 1)
        self.assertEqual(result["contrasts"]["sequence_vs_first"]["point"], 0)
        self.assertEqual(sum(s["planned_roots"] for s in result["strata"]), 32)
        self.assertEqual(sum(sum(s["branch_dispositions"].values()) for s in result["strata"]), 192)

    def test_unknown_cut_and_branch_are_not_deleted_from_bounds(self):
        group = [r["root_id"] for r in self.design
                 if (r["nominal_time_epoch"], r["old_age"]) == (24, 1)]
        self.cuts = [row for row in self.cuts
                     if (row["root_id"], row["head"]) != (group[0], HEADS[0])]
        self.branches = [row for row in self.branches
                         if (row["root_id"], row["head"]) != (group[0], HEADS[0])
                         and (row["root_id"], row["head"], row["arm"]) != (group[1], HEADS[1], NEW)]
        result = summarize(self.roots, self.cuts, self.branches, hold_qualified=False)
        stratum = result["strata"][0]
        self.assertEqual(stratum["root_eligibility"], {"eligible": 3, "excluded": 0, "eligibility_unknown": 1})
        self.assertEqual(stratum["primary"], {"lower": 0.375, "upper": 1, "point": None})
        self.assertEqual(stratum["branch_dispositions"]["NOT_RUN"], 4)
        self.assertEqual(stratum["label_support"]["primary"]["exact_root_labels"], {"positive": 2, "unknown": 1})
        self.assertEqual(stratum["label_support"]["primary"]["head_labels"][str(HEADS[1])]["unknown"], 1)
        sampled = summarize(self.roots, self.cuts, self.branches, hold_qualified=False,
                            bootstrap=dict(seed=20261115, replicates=64, confidence=0.95))
        for name, bound in sampled["contrasts"].items():
            self.assertLessEqual(sampled["bootstrap"]["contrasts"][name]["lower"], bound["lower"])
            self.assertGreaterEqual(sampled["bootstrap"]["contrasts"][name]["upper"], bound["upper"])

    def test_empty_conditioned_stratum_does_not_get_reweighted(self):
        group = {r["root_id"] for r in self.design
                 if (r["nominal_time_epoch"], r["old_age"]) == (24, 1)}
        for row in self.cuts:
            if row["root_id"] in group:
                row["status"] = "PARENT_SUCCESS"
        self.branches = [row for row in self.branches if row["root_id"] not in group]
        result = summarize(self.roots, self.cuts, self.branches, hold_qualified=False)
        self.assertIsNone(result["contrasts"]["primary"]["point"])
        self.assertIsNone(result["contrasts"]["primary"]["lower"])
        self.assertEqual(result["strata"][0]["root_eligibility"]["excluded"], 4)
        sampled = summarize(self.roots, self.cuts, self.branches, hold_qualified=False,
                            bootstrap=dict(seed=20261115, replicates=64, confidence=0.95))
        self.assertEqual(sampled["bootstrap"]["status"], "UNDEFINED_CONDITIONAL_ESTIMAND")
        self.assertEqual(sampled["bootstrap"]["replicates_completed"], 0)
        with self.assertRaises(ValueError):
            summarize(self.roots, self.cuts + self.cuts[:1], self.branches, hold_qualified=False)

    def test_bootstrap_keeps_opposite_head_effects_in_one_root(self):
        for row in self.branches:
            new_success = row["head"] == HEADS[0]
            success = new_success if row["arm"] == NEW else not new_success
            row["status"] = "SUCCESS" if success else "TIMEOUT"
        options = dict(seed=2611150201, replicates=64, confidence=0.95)
        result = summarize(self.roots, self.cuts, self.branches,
                           hold_qualified=False, bootstrap=options)
        inference = result["bootstrap"]
        self.assertEqual(inference["independent_planned_roots"], 24)
        self.assertEqual(inference["contrasts"]["primary"], {"lower": 0, "upper": 0})
        self.assertEqual(inference["contrasts"]["sequence_vs_first"], {"lower": 0, "upper": 0})
        primary = [row["label_support"]["primary"] for row in result["strata"] if row["primary_eligible"]]
        self.assertEqual(sum(row["opposite_head_signs"] for row in primary), 24)
        self.assertTrue(all(row["exact_root_labels"] == {"tie": 4} for row in primary))
        reversed_result = summarize(list(reversed(self.roots)), list(reversed(self.cuts)),
                                    list(reversed(self.branches)), hold_qualified=False, bootstrap=options)
        self.assertEqual(result, reversed_result)

    def test_bootstrap_preserves_shared_contrasts_and_fixed_stratum_weights(self):
        def cluster(value):
            bounds = {"lower": value, "upper": value}
            return {"eligibility": "eligible", "primary": bounds, "sequence_vs_first": bounds}

        groups = [[cluster(-1), cluster(1)]] + [[cluster(0), cluster(0)] for _ in range(5)]
        observed = {key: {"lower": 0, "upper": 0} for key in ("primary", "sequence_vs_first")}
        result = bootstrap_intervals(groups, observed, dict(seed=20261115, replicates=256, confidence=0.95))
        self.assertEqual(result["contrasts"]["primary"], result["contrasts"]["sequence_vs_first"])
        self.assertAlmostEqual(result["contrasts"]["primary"]["lower"], -1 / 6)
        self.assertAlmostEqual(result["contrasts"]["primary"]["upper"], 1 / 6)
        self.assertEqual(result["empty_conditional_draws_by_primary_stratum"], [0] * 6)

    def test_bootstrap_keeps_empty_draws_and_requires_explicit_settings(self):
        eligible = {"eligibility": "eligible", "primary": {"lower": 0, "upper": 0},
                    "sequence_vs_first": {"lower": 0, "upper": 0}}
        group = [eligible] + [{"eligibility": "excluded"} for _ in range(3)]
        groups = [group] + [[eligible] for _ in range(5)]
        observed = {key: {"lower": 0, "upper": 0} for key in ("primary", "sequence_vs_first")}
        result = bootstrap_intervals(groups, observed, dict(seed=20261115, replicates=128, confidence=0.95))
        self.assertGreater(result["empty_conditional_draws_by_primary_stratum"][0], 0)
        self.assertLess(result["contrasts"]["primary"]["lower"], 0)
        self.assertGreater(result["contrasts"]["primary"]["upper"], 0)
        for options in ({}, {"seed": True, "replicates": 64, "confidence": 0.95},
                        {"seed": 1, "replicates": 1, "confidence": 0.95}):
            with self.assertRaises(ValueError):
                bootstrap_intervals(groups, observed, options)


if __name__ == "__main__":
    unittest.main()
