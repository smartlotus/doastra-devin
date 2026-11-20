import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

from manipulation_lab import tui
from manipulation_lab.storage import ROOT, file_hash, inside, read_json, write_json
from manipulation_lab.telemetry import progress


class SamplingTuiTests(unittest.TestCase):
    def setUp(self):
        base = ROOT / ".runtime/tmp"
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.base = inside(self.temporary.name)
        self.uniform = self.base / "uniform"
        self.balanced = self.base / "balanced"
        self.spec = self.base / "spec.json"
        write_json(self.spec, {
            "schema_version": "sampling-experiment-spec-v2",
            "experiment_id": "test_sampling_tui",
            "frozen": True,
            "common_train_spec": {"updates": 500},
            "arms": [
                {"name": "uniform", "run_path": str(self.uniform)},
                {"name": "motion_balanced", "run_path": str(self.balanced)},
            ],
        })

    def tearDown(self):
        self.temporary.cleanup()

    def test_monitor_is_read_only_and_reports_both_arms(self):
        view = tui.sampling_snapshot(self.spec)
        self.assertEqual([row["status"] for row in view["rows"]], ["WAITING", "WAITING"])
        self.assertFalse(self.uniform.exists())
        self.assertFalse(self.balanced.exists())
        rendered = tui.render_sampling(view, width=79)
        self.assertTrue(all(len(line) <= 79 for line in rendered.splitlines()))
        self.assertIn("READ-ONLY MONITOR", rendered)

    def test_monitor_reports_checkpoint_trace_and_pause_request(self):
        self.uniform.mkdir()
        progress(self.uniform, "train", "RUNNING", 2, 500, elapsed=12., budget=300)
        checkpoint = self.uniform / "checkpoints/step_000002"
        checkpoint.mkdir(parents=True)
        (checkpoint / "state.pt").write_bytes(b"committed-state")
        write_json(checkpoint / "checkpoint.json", {"sha256": file_hash(checkpoint / "state.pt")})
        write_json(self.uniform / "LATEST.json", {"path": "checkpoints/step_000002", "step": 2})
        write_json(self.uniform / "SAMPLING_TRACE.json", {
            "status": "running", "updates_recorded": 2,
            "updates": [
                {"samples": [{"branch": "uniform"}, {"branch": "motion"}]},
                {"samples": [{"branch": "uniform"}]},
            ],
        })
        with patch.object(tui, "file_hash", wraps=tui.file_hash) as checkpoint_hash:
            view = tui.sampling_snapshot(self.spec)
            first_hash_count = checkpoint_hash.call_count
            tui.sampling_snapshot(self.spec)
            self.assertEqual(checkpoint_hash.call_count, first_hash_count)
        row = view["rows"][0]
        self.assertEqual(row["status"], "RUNNING")
        self.assertEqual(row["checkpoint_status"], "VALID")
        self.assertEqual(row["checkpoint_step"], 2)
        self.assertEqual(row["sample_counts"], {"uniform": 2, "motion": 1})
        (self.uniform / "STOP").touch()
        self.assertEqual(tui.sampling_snapshot(self.spec)["rows"][0]["status"], "PAUSE_REQUESTED")

    def test_once_command_prints_snapshot_without_starting_or_stopping_work(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            tui.run_sampling_tui(self.spec, once=True)
        self.assertIn("test_sampling_tui", output.getvalue())
        self.assertFalse(self.uniform.exists())
        self.assertFalse(self.balanced.exists())

    def test_monitor_still_accepts_legacy_frozen_spec_schema(self):
        legacy = self.base / "legacy_spec.json"
        data = read_json(self.spec)
        data["schema_version"] = "sampling-experiment-spec-v1"
        write_json(legacy, data)
        view = tui.sampling_snapshot(legacy)
        self.assertEqual(view["experiment_id"], "test_sampling_tui")

    def test_v2_monitor_never_shows_green_complete_for_overrun_or_null_validation(self):
        spec = read_json(self.spec)
        spec["common_train_spec"]["max_seconds"] = 300
        write_json(self.spec, spec, replace=True)
        self.balanced.mkdir()
        report = {
            "budget_contract_version": 2, "status": "COMPLETE", "complete": True,
            "updates_complete": True, "checkpoint_committed": True,
            "validation_complete": False, "final_validation_l1": None,
            "budget_compliant": False, "steps": 500, "planned": 500,
            "active_total_seconds": 323.89, "seconds": 323.89, "wall_seconds": 437.05,
        }
        write_json(self.balanced / "TRAINING_REPORT.json", report)
        row = tui.sampling_snapshot(self.spec)["rows"][1]
        self.assertEqual(row["status"], "BUDGET_OVERRUN")
        rendered = tui.render_sampling(tui.sampling_snapshot(self.spec), width=140)
        self.assertIn("BUDGET_OVERRUN", rendered)
        self.assertIn("samples: uniform=0 motion=0", rendered)
        self.assertIn("--", rendered)
        report.update(active_total_seconds=250, seconds=250, budget_compliant=True)
        write_json(self.balanced / "TRAINING_REPORT.json", report, replace=True)
        self.assertEqual(tui.sampling_snapshot(self.spec)["rows"][1]["status"], "BUDGET_STATUS_UNKNOWN")


if __name__ == "__main__":
    unittest.main()
