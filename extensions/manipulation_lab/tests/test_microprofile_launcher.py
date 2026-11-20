import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_budget_microprofile as launcher
from run_budget_microprofile import monitor_child, should_start_second_arm
from manipulation_lab.runtime import Blocked


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeWorker:
    def __init__(self, clocks, exit_at):
        self.clocks = clocks
        self.exit_at = exit_at
        self.returncode = None

    def poll(self):
        if self.clocks.now >= self.exit_at:
            self.returncode = 0
        return self.returncode


class MicroprofileLauncherTests(unittest.TestCase):
    def test_deadline_requests_stop_once_and_waits_for_worker_exit(self):
        clocks = FakeClock()
        worker = FakeWorker(clocks, exit_at=5)
        stops = []
        code, requested = monitor_child(
            worker, deadline=3,
            request_stop=lambda reason: stops.append((reason, clocks.now)),
            status_reader=lambda: {"done": 2, "total": 20, "elapsed_seconds": clocks.now,
                                   "status": "RUNNING"},
            clock=clocks.clock, sleep=clocks.sleep, output=lambda _: None)
        self.assertEqual(code, 0)
        self.assertTrue(requested)
        self.assertEqual(stops, [("whole_wall_window_exhausted", 3.0)])
        self.assertEqual(clocks.now, 5.0)

    def test_second_arm_needs_its_full_active_cap_in_the_shared_window(self):
        self.assertFalse(should_start_second_arm(59.9, 60))
        self.assertTrue(should_start_second_arm(60, 60))
        clocks = FakeClock()
        worker = FakeWorker(clocks, exit_at=2)
        stops = []
        code, requested = monitor_child(
            worker, deadline=10, request_stop=lambda reason: stops.append(reason),
            status_reader=lambda: None,
            clock=clocks.clock, sleep=clocks.sleep, output=lambda _: None)
        self.assertEqual(code, 0)
        self.assertFalse(requested)
        self.assertEqual(stops, [])

    def test_resource_gate_refusal_starts_no_training_child(self):
        spec = {"budget": dict(launcher.EXPECTED_BUDGET)}
        arms = [({"name": "uniform"}, launcher.ROOT / ".runtime/training/unstarted_microprofile_test")]
        with patch.object(launcher, "validate_static_spec", return_value=(spec, arms)), \
             patch.object(launcher.shutil, "which", return_value="powershell.exe"), \
             patch.object(launcher, "preflight", side_effect=Blocked("busy GPU")), \
             patch.object(launcher, "write_json"), \
             patch.object(launcher.subprocess, "Popen") as worker:
            self.assertEqual(launcher.launch(launcher.SPEC_PATH), 3)
            worker.assert_not_called()

    def test_one_click_route_invokes_only_the_two_bounded_train_arms(self):
        temp_root = launcher.ROOT / ".runtime/tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as directory:
            root = Path(directory)
            spec_path = root / "MICROPROFILE_SPEC.json"
            spec_path.write_text("{}\n", encoding="utf-8")
            result_path = root / "MICROPROFILE.json"
            spec = {"profile_id": launcher.PROFILE_ID, "budget": dict(launcher.EXPECTED_BUDGET),
                    "input": {"dataset_path": "datasets/cube_place_cohort_a"}}
            arms = [({"name": mode, "run_path": f".runtime/training/test_{mode}",
                      "config_path": f"configs/test_{mode}.json", "config_sha256": mode},
                     root / ".runtime/training" / mode)
                    for mode in ("uniform", "motion_balanced")]
            receipts = [{"arm": mode, "status": "COMPLETE", "steps": 20,
                         "active_total_seconds": 20.0, "budget_compliant": True,
                         "checkpoint_valid": True, "trace_valid": True,
                         "final_validation_l1": 0.5}
                        for mode in ("uniform", "motion_balanced")]
            class Worker:
                pid = 12345
            with patch.object(launcher, "ROOT", root), \
                 patch.object(launcher, "SPEC_PATH", spec_path), \
                 patch.object(launcher, "RESULT_PATH", result_path), \
                 patch.object(launcher, "validate_static_spec", return_value=(spec, arms)), \
                 patch.object(launcher.shutil, "which", return_value="powershell.exe"), \
                 patch.object(launcher, "preflight", return_value={}), \
                 patch.object(launcher, "monitor_child", return_value=(0, False)), \
                 patch.object(launcher, "collect_arm", side_effect=receipts), \
                 patch.object(launcher.subprocess, "Popen", return_value=Worker()) as workers:
                self.assertEqual(launcher.launch(spec_path), 0)
                self.assertEqual(workers.call_count, 2)
                for call in workers.call_args_list:
                    command = call.args[0]
                    self.assertIn("run.ps1", command[3])
                    self.assertEqual(command[4], "train")
                    self.assertNotIn("--execute", command)
            result = launcher.read_json(result_path)
            self.assertEqual(result["status"], "COMPLETE")
            self.assertIsNone(result["effect_metrics"])
            self.assertEqual([row["arm"] for row in result["arms"]], ["uniform", "motion_balanced"])


if __name__ == "__main__":
    unittest.main()
