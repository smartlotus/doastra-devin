"""Periodic validation history: every checkpoint records the validation L1 so
that convergence-mode (plateau) monitoring is possible during training.

Empirical motivation: same-recipe seeds bifurcate into learn / no-learn modes
by ~1000 updates in the training-loss trajectory (see
reports/m1_transport_20260925/analysis/CONVERGENCE_BIMODALITY.md); without
periodic validation measurements an in-training mode alarm is impossible.
"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from manipulation_lab.learning import TrainSpec, load_checkpoint, train
from manipulation_lab.storage import ROOT, read_json

DATASET = ROOT / "datasets/cube_place_cohort_a"


def tiny_spec(seed):
    return TrainSpec(
        updates=3, batch_size=1, learning_rate=.0001, seed=seed, sampler_seed=seed + 1,
        chunk_size=4, action_steps=1, dim_model=64, encoder_layers=1,
        max_seconds=300, checkpoint_every=1, device="cpu", purpose="development_only",
        resource_scope="manipulation_lab")


class ValidationHistoryTests(unittest.TestCase):
    def test_history_records_initial_and_every_checkpoint(self):
        temporary_root = ROOT / ".runtime/training"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temp:
            spec = tiny_spec(85201)
            with patch("manipulation_lab.learning.preflight", return_value={}), \
                 contextlib.redirect_stdout(io.StringIO()):
                report = train(Path(temp) / "run", DATASET, spec)
            history = report["validation_history"]
            self.assertEqual([row["step"] for row in history], [0, 1, 2, 3])
            self.assertTrue(all(row["l1"] is not None and row["l1"] > 0 for row in history))
            state = load_checkpoint(report["checkpoint"])
            self.assertEqual(state["validation_history"], history)

    def test_resume_preserves_and_extends_the_history(self):
        temporary_root = ROOT / ".runtime/training"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temp:
            spec = tiny_spec(85211)
            with patch("manipulation_lab.learning.preflight", return_value={}), \
                 contextlib.redirect_stdout(io.StringIO()):
                control = train(Path(temp) / "control", DATASET, spec)
                partial = train(Path(temp) / "paused", DATASET, spec, pause_after=1)
                resumed = train(Path(temp) / "paused", DATASET, spec, resume=True)
            self.assertEqual(control["validation_history"], resumed["validation_history"])
            self.assertEqual([row["step"] for row in partial["validation_history"]], [0, 1])

    def test_validation_history_is_deterministic_for_a_fixed_seed(self):
        temporary_root = ROOT / ".runtime/training"
        temporary_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=temporary_root) as temp:
            spec = tiny_spec(85221)
            with patch("manipulation_lab.learning.preflight", return_value={}), \
                 contextlib.redirect_stdout(io.StringIO()):
                first = train(Path(temp) / "a", DATASET, spec)
                second = train(Path(temp) / "b", DATASET, spec)
            self.assertEqual(first["validation_history"], second["validation_history"])


if __name__ == "__main__":
    unittest.main()
