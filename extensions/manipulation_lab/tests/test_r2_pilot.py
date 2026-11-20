"""Guard rails for the spent R2 identity: the record stays, the launcher stays closed.

R2 ran on 2026-09-24 23:03 (operation 20260924_230342_a0b1d617, COMPLETE) and answered its
pre-registered gate (both development signals false; see
reports/r2_contract_20260925/experiment_001/DELIVERY.md). Development continued afterwards
(the measurement tool and the dataset module were made contract-aware), so its pinned source
hash moved on: the launcher must refuse to dispatch this spent identity again.
"""
import unittest
from pathlib import Path
from unittest.mock import patch

from manipulation_lab import r2_pilot
from manipulation_lab.r2_pilot import validate_freeze
from manipulation_lab.storage import ROOT, file_hash, inside, read_json

ALLOWED_DRIFT = {"src/manipulation_lab/dataset.py", "src/manipulation_lab/evaluation.py",
                 "src/manipulation_lab/learning.py", "src/manipulation_lab/runner.py",
                 "src/manipulation_lab/runtime.py", "src/manipulation_lab/__main__.py",
                 "scripts/run.ps1", "scripts/freeze_contract_identity.py"}


class SpentIdentityTests(unittest.TestCase):
    def record(self):
        frozen = read_json(r2_pilot.FREEZE)
        self.assertEqual(frozen["schema_version"], "c3-r2-contract-freeze-v1")
        self.assertEqual(frozen["status"], "PREPARED_NOT_LAUNCHED")
        self.assertEqual(frozen["expected_stages"], ["train", "baseline", "evaluate", "compare"])
        missing, drifted = [], []
        for relative, expected in frozen["sha256"].items():
            if not (ROOT / relative).exists():
                missing.append(relative)
            elif file_hash(inside(relative)) != expected:
                drifted.append(relative)
        self.assertEqual(missing, [])
        self.assertEqual(set(drifted), ALLOWED_DRIFT)
        return frozen

    def test_spent_launcher_fails_closed(self):
        self.record()
        with self.assertRaisesRegex(ValueError, "drift"):
            validate_freeze()

    def test_drifted_pinned_input_is_refused(self):
        with patch("manipulation_lab.r2_pilot.file_hash", return_value="0" * 64):
            with self.assertRaisesRegex(ValueError, "drift"):
                validate_freeze()

    def test_config_data_and_gate_inputs_are_unchanged_in_the_record(self):
        frozen = self.record()
        for relative in ("configs/c3_r2_plan_20260925_001.json",
                         "configs/c3_r2_train_20260925_001.json",
                         "configs/c3_r2_collect_20260925_001.json",
                         "configs/r1_estimator_calibration_20260924.json",
                         "reports/r1_contract_20260924/estimator_001/ESTIMATOR_GATE.json"):
            self.assertIn(relative, frozen["sha256"])
            self.assertNotIn(relative, ALLOWED_DRIFT)
        self.assertEqual(frozen["dataset_bundle_file_sha256"],
                         file_hash(inside(frozen["dataset"]) / "bundle.json"))

    def test_contract_refusals_still_hold_under_stable_hashes(self):
        table = read_json(r2_pilot.FREEZE)["sha256"]

        def stable(path):
            candidate = Path(path).resolve()
            try:
                key = candidate.relative_to(ROOT).as_posix()
            except ValueError:
                key = candidate.as_posix()
            return table[key]

        for name, plan in (
                ("research", {"purpose": "research",
                              "training": {"resource_scope": "manipulation_lab",
                                           "task_reference": "goal_position_v1"},
                              "collection": {}, "dataset": "datasets/c3_x_offset_20260924_001"}),
                ("separate_feature", {"purpose": "development_only",
                                      "training": {"resource_scope": "manipulation_lab",
                                                   "task_reference": "separate_feature_v1"},
                                      "collection": {}, "dataset": "datasets/c3_x_offset_20260924_001"})):
            with self.subTest(name):
                patches = [patch("manipulation_lab.r2_pilot.file_hash", side_effect=stable),
                           patch("manipulation_lab.r2_pilot.load_plan", return_value=plan)]
                if name == "separate_feature":
                    patches.append(patch("manipulation_lab.r2_pilot.TASK_REFERENCE_CONTRACTS",
                                         {"separate_feature_v1": {"access": "simulator_geometry",
                                                                  "shape": (2,)}}))
                for item in patches:
                    item.start()
                try:
                    with self.assertRaisesRegex(ValueError, "another contract or profile"):
                        validate_freeze()
                finally:
                    for item in patches:
                        item.stop()
