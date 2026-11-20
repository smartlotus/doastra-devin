import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from manipulation_lab.learning import TrainSpec, load_checkpoint, train
from manipulation_lab.storage import ROOT, read_json


DATASET = ROOT / "datasets/learning_dev16_v1"


class FakeClock:
    def __init__(self):
        self.seconds = 0.0

    def __call__(self):
        return self.seconds

    def advance(self, seconds):
        self.seconds += seconds


class TinyPolicy(torch.nn.Module):
    def __init__(self, clock, update_seconds=0.0):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.clock = clock
        self.update_seconds = update_seconds

    def forward(self, batch):
        self.clock.advance(self.update_seconds)
        return self.weight.square(), {}


class FakeChunkDataset:
    def __init__(self, *args, **kwargs):
        pass

    def sampling_contract(self, **kwargs):
        return {"schema_version": "fake-sampler-v1", "mode": kwargs["mode"],
                "algorithm": "test-fixed", "partition": "train"}

    def sample(self, rng, batch_size, *, sampling_contract, return_trace):
        return [(0, 0)] * batch_size, [
            {"episode_id": "fake-train", "start_frame": 0, "branch": "uniform"}
            for _ in range(batch_size)]

    def batch(self, indices, device):
        return {}


class TrainingBudgetFlowTests(unittest.TestCase):
    def setUp(self):
        self.base = ROOT / ".runtime/training"
        self.base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=self.base)
        self.output = Path(self.temporary.name)
        self.bundle = read_json(DATASET / "bundle.json")["payload"]
        self.clock = FakeClock()
        self.validation_calls = 0

    def tearDown(self):
        self.temporary.cleanup()

    def spec(self, **changes):
        values = {"updates": 2, "batch_size": 1, "chunk_size": 4, "action_steps": 1,
                  "dim_model": 64, "encoder_layers": 1, "checkpoint_every": 2,
                  "max_seconds": 100, "device": "cpu", "purpose": "development_only",
                  "resource_scope": "manipulation_lab"}
        values.update(changes)
        return TrainSpec(**values)

    def run_fake(self, name, spec, *, model_update_seconds=0.0, validation_advance=0.0,
                 resume=False, pause_after=None, refuse_model=False):
        def fake_validation(policy, dataset, device):
            self.validation_calls += 1
            if self.validation_calls == 1:
                self.clock.advance(validation_advance)
            return 0.5

        model_factory = (lambda *_: TinyPolicy(self.clock, model_update_seconds))
        if refuse_model:
            model_factory = lambda *_: (_ for _ in ()).throw(AssertionError("Model was loaded after budget refusal"))
        with patch("manipulation_lab.learning.verify_dataset", return_value=self.bundle), \
             patch("manipulation_lab.learning.ChunkDataset", FakeChunkDataset), \
             patch("manipulation_lab.learning.identity", return_value={"files": {}}), \
             patch("manipulation_lab.learning.runtime_identity", return_value={"versions": "fake"}), \
             patch("manipulation_lab.learning.preflight", return_value={}), \
             patch("manipulation_lab.learning.model", side_effect=model_factory), \
             patch("manipulation_lab.learning.validation", side_effect=fake_validation), \
             contextlib.redirect_stdout(io.StringIO()):
            return train(self.output / name, DATASET, spec, resume=resume,
                         pause_after=pause_after, _monotonic_clock=self.clock)

    def test_budget_too_small_for_initialization_never_constructs_model(self):
        run = self.output / "no_model"
        result = self.run_fake("no_model", self.spec(max_seconds=10), refuse_model=True)
        self.assertEqual(result["status"], "BUDGET_EXHAUSTED")
        self.assertEqual(result["steps"], 0)
        self.assertFalse(result["checkpoint_committed"])
        self.assertIsNone(result["final_validation_l1"])
        self.assertEqual(self.validation_calls, 0)
        self.assertFalse((run / "LATEST.json").exists())
        self.assertEqual(read_json(run / "BUDGET_LEDGER.json")["status"], "BUDGET_EXHAUSTED")

    def test_budget_reserve_stops_updates_and_skips_final_validation(self):
        run = self.output / "reserve"
        result = self.run_fake("reserve", self.spec(max_seconds=60), validation_advance=40)
        self.assertEqual(result["status"], "BUDGET_EXHAUSTED")
        self.assertEqual(result["steps"], 0)
        self.assertTrue(result["checkpoint_committed"])
        self.assertTrue(result["budget_compliant"])
        self.assertIsNone(result["final_validation_l1"])
        self.assertEqual(self.validation_calls, 1)
        self.assertEqual(read_json(run / "LATEST.json")["step"], 0)
        self.assertEqual(read_json(run / "SAMPLING_TRACE.json")["status"], "partial")

    def test_completed_update_crossing_cap_is_visible_and_not_comparable(self):
        run = self.output / "overrun"
        result = self.run_fake("overrun", self.spec(updates=1), model_update_seconds=110)
        self.assertEqual(result["steps"], 1)
        self.assertTrue(result["updates_complete"])
        self.assertTrue(result["checkpoint_committed"])
        self.assertFalse(result["complete"])
        self.assertFalse(result["budget_compliant"])
        self.assertEqual(result["status"], "BUDGET_OVERRUN")
        self.assertGreaterEqual(result["overrun_seconds"], 10)
        self.assertIsNone(result["final_validation_l1"])
        self.assertEqual(self.validation_calls, 1)
        self.assertEqual(read_json(run / "SAMPLING_TRACE.json")["status"], "partial")
        ledger = read_json(run / "BUDGET_LEDGER.json")
        self.assertEqual(ledger["status"], "BUDGET_OVERRUN")
        self.assertTrue({"sample_selection", "batch_materialization",
                         "forward_backward_optimizer_host_observed",
                         "checkpoint_state_serialization_and_commit",
                         "trace_and_pointer_persistence", "telemetry_persistence"}
                        .issubset(ledger["stage_seconds"]))
        with self.assertRaisesRegex(ValueError, "terminal"):
            self.run_fake("overrun", self.spec(updates=1), resume=True)

    def test_two_pauses_resume_committed_model_rng_and_sampler_state(self):
        spec = self.spec(updates=3, max_seconds=100)
        first = self.run_fake("paused", spec, model_update_seconds=5, pause_after=1)
        self.assertEqual((first["status"], first["steps"]), ("PAUSED", 1))
        self.assertEqual(self.validation_calls, 1)
        second = self.run_fake("paused", spec, model_update_seconds=5, resume=True, pause_after=2)
        self.assertEqual((second["status"], second["steps"]), ("PAUSED", 2))
        # Step 2 is a checkpoint boundary: the periodic validation history
        # measurement fires there (initial + periodic@2), not on resume setup.
        self.assertEqual(self.validation_calls, 2)
        third = self.run_fake("paused", spec, model_update_seconds=5, resume=True)
        self.assertEqual((third["status"], third["steps"]), ("COMPLETE", 3))
        self.assertEqual(self.validation_calls, 3)
        self.assertAlmostEqual(third["active_total_seconds"], 15)
        self.assertEqual([row["step"] for row in third["validation_history"]], [0, 2, 3])
        self.assertEqual(len(read_json(self.output / "paused/BUDGET_LEDGER.json")["sessions"]), 3)
        resumed = load_checkpoint(third["checkpoint"])
        self.assertEqual(resumed["step"], 3)
        self.assertEqual(len(resumed["sample_trace"]), 3)
        self.assertEqual(len(resumed["losses"]), 3)
        # The last checkpoint commits before the final validation, so its
        # history is a strict prefix of the terminal report's history.
        self.assertEqual(resumed["validation_history"], third["validation_history"][:-1])
        self.clock = FakeClock()
        self.validation_calls = 0
        control = self.run_fake("control", spec, model_update_seconds=5)
        uninterrupted = load_checkpoint(control["checkpoint"])
        self.assertEqual(resumed["losses"], uninterrupted["losses"])
        self.assertEqual(resumed["sampler"], uninterrupted["sampler"])
        self.assertEqual(resumed["sample_trace"], uninterrupted["sample_trace"])
        for key in resumed["model"]:
            self.assertTrue(torch.equal(resumed["model"][key], uninterrupted["model"][key]), key)
        for key, values in resumed["optimizer"]["state"].items():
            for name, value in values.items():
                comparison = uninterrupted["optimizer"]["state"][key][name]
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(value, comparison), f"{key}.{name}")
                else:
                    self.assertEqual(value, comparison)

    def test_failed_next_checkpoint_leaves_latest_at_last_complete_step(self):
        spec = self.spec(updates=2)
        run = self.output / "disk_failure"
        first = self.run_fake("disk_failure", spec, pause_after=1)
        self.assertEqual(first["steps"], 1)
        self.assertEqual(read_json(run / "LATEST.json")["step"], 1)
        with patch("manipulation_lab.learning.atomic_write", side_effect=OSError("fake disk full")):
            with self.assertRaisesRegex(OSError, "fake disk full"):
                self.run_fake("disk_failure", spec, resume=True)
        self.assertEqual(read_json(run / "LATEST.json")["step"], 1)
        self.assertEqual(read_json(run / "BUDGET_LEDGER.json")["status"], "FAILED")
        self.assertTrue((run / "checkpoints/.pending_000002").exists())

    def test_corrupt_newest_checkpoint_refuses_resume(self):
        spec = self.spec(updates=2)
        run = self.output / "corrupt"
        self.run_fake("corrupt", spec, pause_after=1)
        checkpoint = run / "checkpoints/step_000001/state.pt"
        with checkpoint.open("ab") as stream:
            stream.write(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.run_fake("corrupt", spec, resume=True)
        self.assertEqual(read_json(run / "LATEST.json")["step"], 1)
        self.assertEqual(read_json(run / "BUDGET_LEDGER.json")["status"], "FAILED")


if __name__ == "__main__":
    unittest.main()
