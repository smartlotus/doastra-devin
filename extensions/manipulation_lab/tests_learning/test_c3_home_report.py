"""The C3 home stage report must stay silent until the frozen pilot stages actually ran."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from manipulation_lab.c3_home_report import write_home_report
from manipulation_lab.storage import ROOT, inside, read_json, write_json


class C3HomeReportTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / ".runtime/tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.tmp = inside(self.temporary.name)
        self.suffix = Path(self.temporary.name).name.split("_")[-1]
        write_json(self.tmp / "collect.json", {"run": f".runtime/rehearsals/c3_report_{self.suffix}",
                                              "task": "cube_place", "seeds": [875120], "max_seconds": 600,
                                              "reset_profile": "c3_x_offset_v1"}, replace=True)
        write_json(self.tmp / "train.json",
                   read_json(ROOT / "configs/c3_home_train_20260924_001.json"), replace=True)
        self.plan_path = self.tmp / "plan.json"
        write_json(self.plan_path, {"name": "C3 report unit plan", "purpose": "development_only",
                                    "collection_config": str(self.tmp / "collect.json"),
                                    "training_config": str(self.tmp / "train.json"),
                                    "dataset": f"datasets/c3_report_{self.suffix}",
                                    "training_run": f".runtime/training/c3_report_{self.suffix}",
                                    "evaluation": {"seeds": [875300],
                                                   "baseline_run": f".runtime/evaluation/c3_report_base_{self.suffix}",
                                                   "run": f".runtime/evaluation/c3_report_run_{self.suffix}",
                                                   "spatial_run": f".runtime/evaluation/c3_report_spatial_{self.suffix}",
                                                   "max_seconds": 600, "spatial_max_seconds": 600},
                                    "comparison": f"reports/c3_report_{self.suffix}/paired.json"}, replace=True)
        self.out = self.tmp / "HOME_STAGE_REPORT.json"

    def tearDown(self):
        self.temporary.cleanup()

    def report(self):
        with patch("manipulation_lab.c3_home_report.PLAN", self.plan_path), \
                patch("manipulation_lab.c3_home_report.OUT", self.out), \
                patch("manipulation_lab.c3_pilot.validate_freeze", return_value=None):
            return write_home_report()

    def test_report_waits_instead_of_claiming_an_unrun_home_success(self):
        result = self.report()
        self.assertEqual(result["status"], "WAITING")
        self.assertIn("baseline", result["reason"])
        self.assertFalse(self.out.exists())
