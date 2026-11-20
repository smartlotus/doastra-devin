import tempfile
import sys
import unittest
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from manipulation_lab import __main__ as cli, runtime
from manipulation_lab.storage import ROOT, inside, write_json


class SamplingRuntimeIsolationTests(unittest.TestCase):
    def test_branch_scope_ignores_parent_controls_but_obeys_local_stop(self):
        temp_root = ROOT / ".runtime/tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temp:
            base = inside(temp)
            branch_root = base / "branch"
            parent_project = base / "parent"
            run = base / "run"
            branch_root.mkdir()
            parent_project.mkdir()
            run.mkdir()
            (parent_project / ".runtime").mkdir()
            (parent_project / "STOP").touch()
            write_json(parent_project / ".runtime/campaign.lock", {"owner": "mainline"})

            with patch.object(runtime, "ROOT", branch_root), patch.object(runtime, "PROJECT", parent_project), \
                    patch.dict("os.environ", {"MANIPULATION_LAB_STOP": ""}):
                self.assertFalse(runtime.should_stop(run, scope="manipulation_lab"))
                self.assertTrue(runtime.should_stop(run, scope="shared_project"))
                (run / "STOP").touch()
                self.assertTrue(runtime.should_stop(run, scope="manipulation_lab"))
                (run / "STOP").unlink()
                (branch_root / ".runtime").mkdir()
                (branch_root / ".runtime/STOP").touch()
                self.assertTrue(runtime.should_stop(run, scope="manipulation_lab"))

    def test_branch_gpu_preflight_does_not_inventory_parent_python_processes(self):
        temp_root = ROOT / ".runtime/tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temp:
            base = inside(temp)
            branch_root = base / "branch"
            parent_project = base / "parent"
            run = base / "run"
            branch_root.mkdir()
            parent_project.mkdir()
            run.mkdir()
            (parent_project / "STOP").touch()
            snapshots = [SimpleNamespace(stdout="0\n"), SimpleNamespace(stdout="")]
            with patch.object(runtime, "ROOT", branch_root), patch.object(runtime, "PROJECT", parent_project), \
                    patch.object(runtime, "process_inventory", side_effect=AssertionError("parent process scan")), \
                    patch.object(runtime.subprocess, "run", side_effect=snapshots) as run_command:
                state = runtime.preflight(scope="manipulation_lab", render=True, run=run)
            self.assertEqual(state["scope"], "manipulation_lab")
            self.assertEqual(state["gpu_utilization_percent"], 0)
            self.assertEqual(state["other_gpu_compute_processes"], [])
            self.assertEqual(run_command.call_count, 2)

    def test_branch_gpu_preflight_blocks_other_compute_processes(self):
        temp_root = ROOT / ".runtime/tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temp:
            base = inside(temp)
            (base / "branch").mkdir()
            (base / "run").mkdir()
            snapshots = [SimpleNamespace(stdout="0\n"), SimpleNamespace(stdout="12345, python.exe\n")]
            with patch.object(runtime, "ROOT", base / "branch"), \
                    patch.object(runtime.subprocess, "run", side_effect=snapshots), \
                    self.assertRaisesRegex(runtime.Blocked, "idle GPU compute window"):
                runtime.preflight(scope="manipulation_lab", render=True, run=base / "run")

    def test_branch_gpu_preflight_ignores_codex_shell_compute_app_by_executable_name(self):
        temp_root = ROOT / ".runtime/tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temp:
            base = inside(temp)
            (base / "branch").mkdir()
            (base / "run").mkdir()
            snapshots = [SimpleNamespace(stdout="0\n"),
                         SimpleNamespace(stdout="71052, C:\\Program Files\\Codex\\ChatGPT.exe\n")]
            with patch.object(runtime, "ROOT", base / "branch"), \
                    patch.object(runtime.subprocess, "run", side_effect=snapshots):
                state = runtime.preflight(scope="manipulation_lab", render=True, run=base / "run")
            self.assertEqual(state["other_gpu_compute_processes"], [])

    def test_pause_cli_writes_stop_only_for_the_exact_run(self):
        temp_root = ROOT / ".runtime/tmp"
        temp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temp_root) as temp:
            run = inside(Path(temp) / "uniform")
            run.mkdir()
            output = io.StringIO()
            with patch.object(sys, "argv", ["manipulation_lab", "pause", "--run", str(run)]), \
                    contextlib.redirect_stdout(output):
                self.assertEqual(cli.main(), 0)
            self.assertTrue((run / "STOP").is_file())
            self.assertEqual(json.loads(output.getvalue())["stop"], str(run / "STOP"))


if __name__ == "__main__":
    unittest.main()
