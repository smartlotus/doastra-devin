"""The dose manifest must really change what the optimiser sees (the R1 lesson)."""
import contextlib
import io
import tempfile
import unittest
from unittest.mock import patch

from manipulation_lab.dataset import create_dose_manifest, verify_dataset
from manipulation_lab.learning import TrainSpec, load_checkpoint, train
from manipulation_lab.storage import ROOT, inside, read_json

DATASET = ROOT / "datasets/learning_dev16_v1"


class DoseLadderTests(unittest.TestCase):
    def setUp(self):
        self.bundle = verify_dataset(DATASET)
        self.train = list(self.bundle["splits"]["train"])
        base = ROOT / ".runtime/training"
        base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=base)
        self.base = inside(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def run_arm(self, level, manifest):
        run = self.base / f"dose_{level}"
        spec = TrainSpec(updates=1, batch_size=1, chunk_size=4, action_steps=1, dim_model=64,
                         encoder_layers=1, checkpoint_every=1, max_seconds=600, device="cpu",
                         train_episode_manifest=str(manifest))
        with patch("manipulation_lab.learning.preflight", return_value={}), \
                patch("manipulation_lab.learning.should_stop", return_value=False), \
                contextlib.redirect_stdout(io.StringIO()):
            report = train(run, DATASET, spec)
        return run, report

    def test_different_doses_train_different_models_from_the_same_seed(self):
        manifests = self.base / "manifests"
        manifests.mkdir(parents=True, exist_ok=True)
        small = manifests / "dose_002.json"
        large = manifests / "dose_005.json"
        create_dose_manifest(DATASET, self.train[:2], dose_level=2, out=small)
        create_dose_manifest(DATASET, self.train[:5], dose_level=5, out=large)
        small_run, small_report = self.run_arm(2, small)
        large_run, large_report = self.run_arm(5, large)
        self.assertTrue(small_report["complete"] and large_report["complete"])
        self.assertNotEqual(small_report["model_digest"], large_report["model_digest"])
        small_manifest = read_json(small_run / "manifest.json")
        large_manifest = read_json(large_run / "manifest.json")
        self.assertIsNotNone(small_manifest["identity"]["training_dose_manifest_sha256"])
        self.assertNotEqual(small_manifest["identity"]["training_dose_manifest_sha256"],
                            large_manifest["identity"]["training_dose_manifest_sha256"])
        self.assertEqual(small_manifest["identity"]["training"]["train_episode_manifest"],
                         str(small))
        small_state = load_checkpoint(inside(small_report["checkpoint"]))
        large_state = load_checkpoint(inside(large_report["checkpoint"]))
        keys = set(small_state["model"]) & set(large_state["model"])
        self.assertTrue(keys)
        import torch
        self.assertTrue(any(not torch.equal(small_state["model"][k], large_state["model"][k])
                            for k in keys))
