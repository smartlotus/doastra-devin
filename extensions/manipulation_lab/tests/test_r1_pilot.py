"""Guard rails for the retired R1 identity: it must stay closed and auditable.

R1 ran on 2026-09-24 with an inert channel (see
reports/r1_contract_20260924/experiment_001/DELIVERY.md). Its frozen record is kept as
evidence, never edited; because the pinned source moved on, its launcher must refuse to
dispatch. The corrected experiment is R2 (tests/test_r2_pilot.py).
"""
import unittest
from pathlib import Path
from unittest.mock import patch

from manipulation_lab import r1_pilot
from manipulation_lab.r1_pilot import validate_freeze
from manipulation_lab.storage import ROOT, file_hash, inside, read_json

ALLOWED_DRIFT = {
    "src/manipulation_lab/dataset.py", "src/manipulation_lab/evaluation.py",
    "src/manipulation_lab/learning.py", "src/manipulation_lab/runner.py",
    "src/manipulation_lab/runtime.py", "src/manipulation_lab/__main__.py",
    "scripts/run.ps1"}


class RetiredIdentityTests(unittest.TestCase):
    def record(self):
        frozen = read_json(r1_pilot.FREEZE)
        self.assertEqual(frozen["schema_version"], "c3-r1-contract-freeze-v1")
        self.assertEqual(frozen["status"], "PREPARED_NOT_LAUNCHED")
        missing, drifted = [], []
        for relative, expected in frozen["sha256"].items():
            if not (ROOT / relative).exists():
                missing.append(relative)
            elif file_hash(inside(relative)) != expected:
                drifted.append(relative)
        self.assertEqual(missing, [])
        self.assertEqual(set(drifted), ALLOWED_DRIFT)
        return frozen

    def test_retired_launcher_fails_closed(self):
        self.record()
        with self.assertRaisesRegex(ValueError, "drift"):
            validate_freeze()

    def test_drifted_pinned_input_is_refused(self):
        with patch("manipulation_lab.r1_pilot.file_hash", return_value="0" * 64):
            with self.assertRaisesRegex(ValueError, "drift"):
                validate_freeze()

    def test_plan_and_data_inputs_are_unchanged_in_the_record(self):
        frozen = self.record()
        for relative in ("configs/c3_r1_plan_20260925_001.json",
                         "configs/c3_r1_train_20260925_001.json",
                         "configs/c3_r1_collect_20260925_001.json",
                         "configs/r1_estimator_calibration_20260924.json",
                         "reports/r1_contract_20260924/estimator_001/ESTIMATOR_GATE.json"):
            self.assertIn(relative, frozen["sha256"])
            self.assertNotIn(relative, ALLOWED_DRIFT)
        self.assertEqual(frozen["dataset_bundle_file_sha256"],
                         file_hash(inside(frozen["dataset"]) / "bundle.json"))

    def test_contract_refusals_still_hold_under_stable_hashes(self):
        table = read_json(r1_pilot.FREEZE)["sha256"]

        def stable(path):
            candidate = Path(path).resolve()
            try:
                key = candidate.relative_to(ROOT).as_posix()
            except ValueError:
                key = candidate.as_posix()
            return table[key]

        cases = (
            ("research", {"purpose": "research",
                          "training": {"resource_scope": "manipulation_lab",
                                       "task_reference": "goal_position_v1"},
                          "collection": {}, "dataset": "datasets/c3_x_offset_20260924_001"}, None),
            ("camera", {"purpose": "development_only",
                        "training": {"resource_scope": "manipulation_lab",
                                     "task_reference": "camera_estimation_v1"},
                        "collection": {}, "dataset": "datasets/c3_x_offset_20260924_001"},
             {"camera_estimation_v1": {"access": "camera"}}))
        for name, plan, contracts in cases:
            with self.subTest(name):
                patches = [patch("manipulation_lab.r1_pilot.file_hash", side_effect=stable),
                           patch("manipulation_lab.r1_pilot.load_plan", return_value=plan)]
                if contracts:
                    patches.append(patch("manipulation_lab.r1_pilot.TASK_REFERENCE_CONTRACTS", contracts))
                for item in patches:
                    item.start()
                try:
                    with self.assertRaisesRegex(ValueError, "another contract or profile"):
                        validate_freeze()
                finally:
                    for item in patches:
                        item.stop()
