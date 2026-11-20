import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from compare_sampling_arms import (
    evaluate_gates,
    frozen_episode_frames,
    prediction_rows,
    require_final_checkpoint,
    sampling_probability_summary,
    validate_comparator_identity,
    summarize_rows,
    validate_arm_identities,
    validate_complete_checkpoint,
    validate_frozen_spec,
    validate_pair_budget,
    validate_training_specs,
)
from manipulation_lab.budget import budget_contract
from manipulation_lab.storage import ROOT, inside


class SamplingComparisonTests(unittest.TestCase):
    def test_prediction_rows_exclude_tail_padding_and_keep_primary_offsets(self):
        targets = np.asarray([[.5, 0., 0., -1.], [.1, .6, 0., 1.]], dtype=np.float64)
        predictions = np.zeros((2, 4, 4), dtype=np.float64)
        valid = np.asarray([[True, True, False, False], [True, False, False, False]])
        rows = prediction_rows(targets, predictions, valid, phases=["approach", "descend"])
        self.assertEqual(len(rows), 3)
        self.assertEqual([(row["start_frame"], row["offset"], row["target_frame"]) for row in rows],
                         [(0, 0, 0), (0, 1, 1), (1, 0, 1)])
        self.assertTrue(all(row["primary_0_3"] and not row["is_pad"] for row in rows))

    def test_empty_moving_group_is_not_a_zero_error_pass(self):
        targets = np.zeros((3, 4), dtype=np.float64)
        predictions = np.zeros((3, 2, 4), dtype=np.float64)
        valid = np.asarray([[True, True], [True, False], [False, False]])
        rows = prediction_rows(targets, predictions, valid)
        metrics = summarize_rows(rows)
        self.assertEqual(metrics["primary_n"], 3)
        self.assertIsNone(metrics["axes"]["dx"]["normalized_error"])
        gates = evaluate_gates(metrics, metrics)
        self.assertFalse(gates["fit_signal_pass"])
        self.assertEqual(gates["intervention_gain"], "NOT_EVALUABLE")

    def test_near_zero_uniform_baseline_is_undetermined(self):
        metrics = {"H": 1e-10, "axes": {
            axis: {"normalized_error": 1e-10, "prediction_spread_p95_p05": .1}
            for axis in ("dx", "dy")}}
        result = evaluate_gates(metrics, metrics)
        self.assertTrue(result["fit_signal_pass"])
        self.assertEqual(result["intervention_gain"], "UNDETERMINED_NEAR_ZERO_UNIFORM_BASELINE")

    def test_sampling_probability_reports_expected_and_observed_without_forcing(self):
        counts = {"total": 1000, "sampled_from_M": 600, "motion": 500, "uniform": 500}
        result = sampling_probability_summary("motion_balanced", counts, 17, 88, .5)
        self.assertAlmostEqual(result["expected_M_member_probability"], .5 + .5 * 17 / 88)
        self.assertEqual(result["observed_M_member_probability"], .6)
        self.assertEqual(result["observed_motion_branch_probability"], .5)

    def test_frozen_episode_frame_count_accepts_both_spec_schema_spellings(self):
        self.assertEqual(frozen_episode_frames({"episode_frames": 88}), 88)
        self.assertEqual(frozen_episode_frames({"frames": 88}), 88)
        with self.assertRaisesRegex(ValueError, "frame count"):
            frozen_episode_frames({"frames": None})

    def test_only_sampling_mode_can_differ_between_train_specs(self):
        uniform = {"seed": 12, "sampling_mode": "uniform", "learning_rate": .0001}
        balanced = {"seed": 12, "sampling_mode": "motion_balanced", "learning_rate": .0001}
        validate_training_specs(uniform, balanced)
        drifted = {**balanced, "learning_rate": .0002}
        with self.assertRaisesRegex(ValueError, "beyond sampling_mode"):
            validate_training_specs(uniform, drifted)

    def test_identity_rejects_drift_outside_sampler_algorithm(self):
        common = {"seed": 12, "sampling_mode": "uniform", "learning_rate": .0001}
        u = {"training": {**common, "sampling_mode": "uniform"}, "dataset_sha256": "d",
             "sampling": {"mode": "uniform", "algorithm": "legacy", "sampler_seed": 3}, "runtime": {"torch": "x"}}
        b = {"training": {**common, "sampling_mode": "motion_balanced"}, "dataset_sha256": "d",
             "sampling": {"mode": "motion_balanced", "algorithm": "bernoulli", "sampler_seed": 3}, "runtime": {"torch": "x"}}
        validate_arm_identities(u, b)
        drifted = {**b, "runtime": {"torch": "y"}}
        with self.assertRaisesRegex(ValueError, "beyond the planned sampling intervention"):
            validate_arm_identities(u, drifted)

    def test_comparator_source_hash_is_bound_when_present(self):
        with patch("compare_sampling_arms.file_hash", return_value="different"):
            with self.assertRaisesRegex(ValueError, "comparator source differs"):
                validate_comparator_identity({"comparison_script_sha256": "frozen"})

    def test_frozen_spec_v2_is_accepted_when_comparator_hash_matches(self):
        from pathlib import Path
        from compare_sampling_arms import file_hash
        import compare_sampling_arms
        validate_frozen_spec({"schema_version": "sampling-experiment-spec-v2", "frozen": True,
                              "common_train_spec": {"updates": 500, "max_seconds": 300},
                              "budget": {"active_seconds_per_arm_max": 300,
                                         "total_active_seconds_max": 600,
                                         "updates_per_arm_max": 500, "total_updates_max": 1000},
                              "comparison_script_sha256": file_hash(Path(compare_sampling_arms.__file__))})

    def test_incomplete_update_count_and_missing_exact_checkpoint_reject(self):
        with self.assertRaisesRegex(ValueError, "incomplete or has the wrong update count"):
            validate_complete_checkpoint({"complete": False, "steps": 499, "planned": 500},
                                         {"step": 499, "identity": "id", "train_spec": {"updates": 500}},
                                         500, "id")
        tmp_root = ROOT / ".runtime/tmp"
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root) as temp:
            run = inside(Path(temp) / "arm")
            run.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "Required final checkpoint is missing"):
                require_final_checkpoint(run, {"checkpoint": str(run / "checkpoints/step_000500")}, 500)

    def test_legacy_budget_fields_are_required_and_the_cap_is_enforced(self):
        training = {"updates": 500, "max_seconds": 300}
        report = {"complete": True, "steps": 500, "planned": 500,
                  "seconds": 299.0, "final_validation_l1": 0.45}
        state = {"step": 500, "identity": "id", "train_spec": training}
        validate_complete_checkpoint(report, state, 500, "id")
        with self.assertRaisesRegex(ValueError, "exceeded"):
            validate_complete_checkpoint({**report, "seconds": 301.0}, state, 500, "id")
        with self.assertRaisesRegex(ValueError, "missing final validation"):
            validate_complete_checkpoint({**report, "final_validation_l1": None}, state, 500, "id")

    def test_v2_complete_requires_budget_validation_and_checkpoint_evidence(self):
        training = {"updates": 500, "max_seconds": 300, "budget_contract_version": 2,
                    "initialization_reserve_seconds": 15.0, "step_admission_reserve_seconds": 20.0,
                    "finalization_reserve_seconds": 10.0}
        contract = budget_contract(training)
        report = {"complete": True, "steps": 500, "planned": 500,
                  "status": "COMPLETE", "budget_status": "COMPLETE",
                  "seconds": 250.0, "active_total_seconds": 250.0, "wall_seconds": 260.0,
                  "accounted_active_stage_seconds": 200.0, "unattributed_active_seconds": 50.0,
                  "budget_contract_version": 2, "budget_contract": contract,
                  "updates_complete": True, "checkpoint_committed": True,
                  "budget_compliant": True, "validation_complete": True,
                  "overrun_seconds": 0.0, "final_validation_l1": 0.45}
        state = {"step": 500, "identity": "id", "train_spec": training,
                 "budget_contract_version": 2, "budget_contract": contract,
                 "budget_snapshot": {"schema_version": "training-budget-ledger-v2",
                                     "budget_contract": contract, "active_total_seconds": 245.0,
                                     "accounted_active_stage_seconds": 200.0,
                                     "unattributed_active_seconds": 45.0}}
        validate_complete_checkpoint(report, state, 500, "id", require_checkpoint_budget=True)
        for changes in ({"budget_compliant": False}, {"active_total_seconds": 301.0},
                        {"validation_complete": False}, {"final_validation_l1": None},
                        {"unattributed_active_seconds": 10.0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_complete_checkpoint({**report, **changes}, state, 500, "id",
                                             require_checkpoint_budget=True)
        with self.assertRaisesRegex(ValueError, "checkpoint budget contract"):
            validate_complete_checkpoint(report, {key: value for key, value in state.items()
                                                   if key not in ("budget_contract", "budget_snapshot")},
                                         500, "id", require_checkpoint_budget=True)
        with self.assertRaisesRegex(ValueError, "Unknown training budget contract version"):
            validate_complete_checkpoint(report, {**state, "train_spec": {**training, "budget_contract_version": 3}},
                                         500, "id", require_checkpoint_budget=True)

    def test_pair_budget_is_independent_of_the_two_arm_caps(self):
        spec = {"schema_version": "sampling-experiment-spec-v2", "frozen": True,
                "common_train_spec": {"updates": 500, "max_seconds": 300},
                "budget": {"active_seconds_per_arm_max": 300,
                           "total_active_seconds_max": 450,
                           "updates_per_arm_max": 500, "total_updates_max": 1000}}
        reports = {"uniform": {"steps": 500, "active_total_seconds": 240},
                   "motion_balanced": {"steps": 500, "active_total_seconds": 240}}
        with self.assertRaisesRegex(ValueError, "total active-time budget"):
            validate_pair_budget(spec, reports)
        spec["budget"]["total_active_seconds_max"] = 600
        self.assertEqual(validate_pair_budget(spec, reports)["total_active_seconds"], 480)


if __name__ == "__main__":
    unittest.main()
