import unittest
from unittest.mock import patch
from manipulation_lab.storage import ROOT
from manipulation_lab.runtime import Blocked
from manipulation_lab.learning import TrainSpec, train
from manipulation_lab.evaluation import evaluate


class PreflightGuardTests(unittest.TestCase):
    def test_busy_resources_leave_no_half_created_run(self):
        dataset = ROOT / "datasets/learning_dev16_v1"
        target = ROOT / ".runtime/training/preflight_must_not_create"
        self.assertFalse(target.exists())
        with patch("manipulation_lab.learning.preflight", side_effect=Blocked("busy")):
            with self.assertRaisesRegex(Blocked, "busy"):
                train(target, dataset, TrainSpec(updates=1))
        self.assertFalse(target.exists())
        target = ROOT / ".runtime/evaluation/preflight_must_not_create"
        self.assertFalse(target.exists())
        checkpoint = ROOT / ".runtime/training/act_dev300/checkpoints/step_000000"
        with patch("manipulation_lab.evaluation.preflight", side_effect=Blocked("busy")):
            with self.assertRaisesRegex(Blocked, "busy"):
                evaluate(target, checkpoint, [749999])
        self.assertFalse(target.exists())
