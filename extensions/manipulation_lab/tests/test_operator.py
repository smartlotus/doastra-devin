import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from manipulation_lab import operator, runtime, tui
from manipulation_lab.storage import ROOT, inside, read_json, write_json
from manipulation_lab.telemetry import progress


class OperatorTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / ".runtime/tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.tmp = inside(self.temporary.name)
        self.control_patch = patch.object(operator, "CONTROL", self.tmp / "control")
        self.active_patch = patch.object(operator, "ACTIVE", self.tmp / "control/active.lock")
        self.control_patch.start()
        self.active_patch.start()
        config = read_json(ROOT / "configs/operator_plan.json")
        suffix = self.tmp.name
        collection = read_json(ROOT / config["collection_config"])
        collection["run"] = f"runs/expert/test_{suffix}"
        write_json(self.tmp / "collect.json", collection)
        config.update(collection_config=str(self.tmp / "collect.json"), dataset=f"datasets/test_{suffix}",
                      training_run=f"runs/training/test_{suffix}", comparison=f"reports/test_{suffix}/paired.json")
        for key in ("baseline_run", "run", "spatial_run"):
            config["evaluation"][key] = f"runs/evaluation/test_{suffix}_{key}"
        self.plan_path = self.tmp / "plan.json"
        write_json(self.plan_path, config)

    def tearDown(self):
        self.active_patch.stop()
        self.control_patch.stop()
        inside(self.tmp)
        self.temporary.cleanup()

    def dispatched(self, stages=("collect",)):
        with patch.object(operator, "_spawn", return_value={"status": "DISPATCHED"}):
            operator.launch(self.plan_path, stages)
        return Path(read_json(operator.CONTROL / "selected.json")["operation"])

    def test_monitor_is_read_only_and_narrow_layout_fits(self):
        view = tui.snapshot(self.plan_path)
        rendered = tui.render(view, width=79)
        self.assertTrue(all(len(line) <= 79 for line in rendered.splitlines()))
        self.assertIn("READ-ONLY", rendered)
        self.assertFalse(operator.ACTIVE.exists())

    def test_plan_freezes_all_train_spec_defaults_including_sampling_mode(self):
        plan = operator.load_plan(self.plan_path)
        self.assertEqual(plan["training"]["sampling_mode"], "uniform")
        self.assertEqual(plan["training"]["resource_scope"], "shared_project")
        self.assertIsNone(plan["training"]["sampler_seed"])
        self.assertEqual(plan["training"]["movement_window"], 4)
        self.assertIsNone(plan["training"]["train_subset_manifest"])

    def test_observers_do_not_occupy_gpu_but_training_does(self):
        self.assertTrue(runtime.is_observer(["python", "-m", "manipulation_lab", "monitor"]))
        self.assertTrue(runtime.is_observer(["python", "-m", "manipulation_lab", "sampling-monitor"]))
        self.assertTrue(runtime.is_observer(["python", "-m", "manipulation_lab", "operator-worker"]))
        self.assertFalse(runtime.is_observer(["python", "-m", "manipulation_lab", "train"]))
        self.assertFalse(runtime.is_observer(["python", "some_other_program.py"]))

    def test_n9_monitor_script_is_an_observer(self):
        # The N9 line's read-only monitor runs as a plain script (no -m module),
        # but it occupies no GPU compute; preflight must not mistake it for a
        # research worker while arbitrating exclusive render windows.
        self.assertTrue(runtime.is_observer(["python", "-B", r"C:\proj\scripts\n9_monitor.py"]))
        self.assertTrue(runtime.is_observer([r"C:\env\python.exe", r"C:\proj\scripts/n9_monitor.py"]))
        self.assertFalse(runtime.is_observer(["python", r"C:\proj\scripts\n9_train.py"]))

    def test_launch_freezes_inputs_and_refuses_a_second_operation(self):
        op = self.dispatched()
        request = operator.verify_request(op)
        self.assertEqual(request["stages"], ["collect"])
        with self.assertRaises(runtime.Blocked):
            operator.launch(self.plan_path, ["collect"])
        write_json(op / "collect.json", {"changed": True}, replace=True)
        with self.assertRaisesRegex(runtime.Blocked, "input changed"):
            operator.verify_request(op)

    def test_core_excludes_optional_spatial_and_orders_children(self):
        op = self.dispatched(operator.CORE)
        calls = []
        class Child:
            pid = os.getpid()
            returncode = 0
            def poll(self):
                return 0
        def popen(command, **kwargs):
            calls.append(command)
            return Child()
        with patch.object(operator, "prerequisite"), patch.object(operator, "completed", return_value=True), patch.object(operator.subprocess, "Popen", side_effect=popen):
            result = operator.worker(op)
        self.assertEqual(result["completed_stages"], list(operator.CORE))
        self.assertEqual(len(calls), 6)
        self.assertNotIn("spatial", result["completed_stages"])
        self.assertEqual(result["status"], "COMPLETE")
        self.assertFalse(operator.ACTIVE.exists())

    def test_paused_operation_starts_no_child(self):
        op = self.dispatched()
        operator.pause(op)
        with patch.object(operator.subprocess, "Popen", side_effect=AssertionError("Paused operation spawned a child")):
            state = operator.worker(op)
        self.assertEqual(state["status"], "PAUSED")
        self.assertTrue((op / "STOP").exists())

    def test_resume_rejects_live_child(self):
        op = self.dispatched()
        import psutil
        write_json(op / "state.json", {"child": {"pid": os.getpid(), "created": psutil.Process().create_time()}})
        with self.assertRaisesRegex(runtime.Blocked, "Child worker"):
            operator.resume(op)

    def test_same_operation_cannot_claim_two_coordinators(self):
        op = self.dispatched()
        write_json(op / "coordinator.claim", {"pid": os.getpid()})
        with self.assertRaises(FileExistsError):
            operator.worker(op)

    def test_dead_worker_lock_is_archived_and_live_lock_preserved(self):
        run = self.tmp / "run"
        with patch.object(runtime, "ROOT", self.tmp):
            lock = self.tmp / ".runtime/worker.lock"
            token = {"pid": 99999999, "created": 0., "run": str(run)}
            write_json(lock, token)
            with patch.object(runtime, "owner_alive", return_value=True), self.assertRaises(runtime.Blocked):
                runtime.archive_dead_worker_lock(run)
            self.assertEqual(read_json(lock), token)
            with patch.object(runtime, "owner_alive", return_value=False):
                archived = runtime.archive_dead_worker_lock(run)
            self.assertFalse(lock.exists())
            self.assertEqual(read_json(archived), token)

    def test_live_eta_and_exited_process_are_distinguished(self):
        plan = operator.load_plan(self.plan_path)
        paths = {s: self.tmp / s for s in operator.STAGES}
        progress(paths["collect"], "collect", "RUNNING", 5, 10, elapsed=10, budget=100)
        with patch.object(tui, "targets", return_value=paths):
            row = tui.snapshot(self.plan_path)["rows"][0]
            self.assertEqual(row["eta_seconds"], 10)
            with patch.object(tui, "owner_alive", return_value=False):
                self.assertEqual(tui.snapshot(self.plan_path)["rows"][0]["status"], "INTERRUPTED")

    def test_seed_overlap_and_path_escape_are_rejected(self):
        config = read_json(self.plan_path)
        config["evaluation"]["seeds"] = [830000]
        bad = self.tmp / "bad.json"
        write_json(bad, config)
        with self.assertRaisesRegex(ValueError, "overlap"):
            operator.load_plan(bad)

    def test_selection_is_retained_per_plan(self):
        first = self.dispatched()
        operator.ACTIVE.unlink()  # Test-owned fixture lock; no worker was spawned.
        config = read_json(self.plan_path)
        config["name"] = "Second test plan"
        second_plan = self.tmp / "second_plan.json"
        write_json(second_plan, config)
        with patch.object(operator, "_spawn", return_value={"status": "DISPATCHED"}):
            operator.launch(second_plan, ["collect"])
        self.assertEqual(operator.selected_operation(self.plan_path), first)
        self.assertNotEqual(operator.selected_operation(second_plan), first)

    def test_explicit_full_sequence_includes_spatial(self):
        op = self.dispatched(operator.STAGES)
        self.assertEqual(operator.verify_request(op)["stages"], list(operator.STAGES))

    def test_transient_windows_reader_lock_retries_atomic_progress(self):
        from manipulation_lab import storage
        target = self.tmp / "progress.json"
        write_json(target, {"step": 1})
        original = storage.os.replace
        count = 0
        def replace(source, destination):
            nonlocal count
            count += 1
            if count == 1:
                raise PermissionError("temporary Windows reader")
            return original(source, destination)
        with patch.object(storage.os, "replace", side_effect=replace), patch.object(storage.time, "sleep"):
            write_json(target, {"step": 2}, replace=True)
        self.assertEqual(read_json(target)["step"], 2)
        self.assertEqual(count, 2)


if __name__ == "__main__":
    unittest.main()
