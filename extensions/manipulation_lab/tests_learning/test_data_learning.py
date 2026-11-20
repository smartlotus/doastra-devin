"""CPU integration tests against the explicit local development fixture."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from manipulation_lab.dataset import ChunkDataset, verify_dataset
from manipulation_lab.learning import TrainSpec, load_checkpoint, train
from manipulation_lab.storage import ROOT, digest, read_json, write_json, inside

DATASET = ROOT / "datasets/learning_dev16_v1"


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = verify_dataset(DATASET)

    def test_partition_groups_and_train_only_statistics(self):
        b = self.bundle
        sets = [set(ids) for ids in b["splits"].values()]
        self.assertTrue(all(not a & b for i, a in enumerate(sets) for b in sets[i + 1:]))
        self.assertEqual(b["stats_from"], b["splits"]["train"])
        self.assertEqual(len(b["attempts"]), 16)

    def test_chunk_tail_mask_and_no_privileged_features(self):
        data = ChunkDataset(DATASET, "train", 16, bundle=self.bundle)
        batch = data.batch([(0, data.rows[0]["frames"] - 1)], "cpu")
        self.assertEqual(batch["action"].shape, (1, 16, 4))
        self.assertEqual(batch["observation.state"].shape, (1, 6))
        self.assertEqual(batch["observation.images.cam_top"].shape, (1, 3, 128, 128))
        self.assertEqual(int(batch["action_is_pad"].sum()), 15)
        self.assertEqual(set(batch), {"observation.state", "observation.images.cam_top", "observation.images.cam_side", "action", "action_is_pad"})

    def test_rehashed_partition_leakage_is_rejected(self):
        import copy
        receipt = read_json(DATASET / "bundle.json")
        bad = copy.deepcopy(receipt)
        bad["payload"]["splits"]["test"].append(bad["payload"]["splits"]["train"][0])
        bad["sha256"] = digest(bad["payload"])
        with patch("manipulation_lab.dataset.read_json", return_value=bad):
            with self.assertRaisesRegex(ValueError, "overlap"):
                verify_dataset(DATASET)

    def test_rehashed_validation_normalization_is_rejected(self):
        import copy
        receipt = read_json(DATASET / "bundle.json")
        bad = copy.deepcopy(receipt)
        bad["payload"]["stats_from"] += bad["payload"]["splits"]["validation"]
        bad["sha256"] = digest(bad["payload"])
        with patch("manipulation_lab.dataset.read_json", return_value=bad):
            with self.assertRaisesRegex(ValueError, "normalization"):
                verify_dataset(DATASET)

    def test_formal_training_refuses_development_data(self):
        with self.assertRaisesRegex(ValueError, "Development data"):
            train(ROOT / "runs/training/should_not_exist", DATASET, TrainSpec(purpose="research", device="cpu", updates=1))


class RealTrainingTests(unittest.TestCase):
    def test_optimizer_rng_sampler_resume_equivalence(self):
        base = ROOT / ".runtime/training"
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as temporary:
            root = inside(temporary)
            spec = TrainSpec(updates=4, batch_size=1, chunk_size=4, action_steps=1,
                             dim_model=64, encoder_layers=1, checkpoint_every=4, max_seconds=600, device="cpu")
            with patch("manipulation_lab.learning.preflight", return_value={}), patch("manipulation_lab.learning.should_stop", side_effect=lambda r, scope=None: (Path(r) / "STOP").exists()), contextlib.redirect_stdout(io.StringIO()):
                control = train(root / "control", DATASET, spec)
                partial = train(root / "paused", DATASET, spec, pause_after=2)
                self.assertEqual(partial["steps"], 2)
                self.assertFalse(partial["complete"])
                resumed = train(root / "paused", DATASET, spec, resume=True)
            self.assertTrue(control["parameters_changed"])
            self.assertEqual(control["model_digest"], resumed["model_digest"])
            a, b = load_checkpoint(control["checkpoint"]), load_checkpoint(resumed["checkpoint"])
            self.assertEqual(a["losses"], b["losses"])
            self.assertEqual(a["sampler"], b["sampler"])
            self.assertEqual(a["sample_trace"], b["sample_trace"])
            self.assertEqual(a["sampling_contract"], b["sampling_contract"])
            sample_trace = read_json(resumed["sampling_trace"])
            self.assertEqual(sample_trace["status"], "complete")
            self.assertEqual(sample_trace["updates_recorded"], 4)
            self.assertEqual([row["update"] for row in sample_trace["updates"]], [1, 2, 3, 4])
            for key in a["model"]:
                self.assertTrue(torch.equal(a["model"][key], b["model"][key]))
            # Checkpoints bind the actual four-dimensional task and processors.
            self.assertEqual(len(a["stats"]["action"]["mean"]), 4)
            self.assertEqual(len(a["stats"]["observation.state"]["mean"]), 6)
            with patch("manipulation_lab.learning.model", side_effect=AssertionError("Completed run loaded model")), contextlib.redirect_stdout(io.StringIO()):
                prior = train(root / "paused", DATASET, spec, resume=True)
            self.assertEqual(prior["model_digest"], resumed["model_digest"])
            with patch("manipulation_lab.learning.runtime_identity", return_value={"changed": True}):
                with self.assertRaisesRegex(ValueError, "drift"):
                    train(root / "paused", DATASET, spec, resume=True)

    def test_budget_and_architecture_validation(self):
        for opts in ({"updates": 1001}, {"max_seconds": 601}, {"action_steps": 17}, {"device": "auto"}, {"learning_rate": float("nan")}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                TrainSpec(**opts)

    def test_closed_loop_seed_leakage_rejected_before_render(self):
        from manipulation_lab.evaluation import evaluate
        fixture = {"task_spec": verify_dataset(DATASET)["task_contract"]["spec"],
                   "train_spec": {"device": "cpu"}, "dataset": str(DATASET)}
        with patch("manipulation_lab.evaluation.load_checkpoint", return_value=fixture):
            with self.assertRaisesRegex(ValueError, "leakage"):
                evaluate(ROOT / ".runtime/evaluation/leak_test", ROOT / ".runtime/fake_checkpoint", [730000])

    def test_joint_geometry_conditions(self):
        from manipulation_lab.env import CubeEnv
        from manipulation_lab.evaluation import conditions
        with CubeEnv() as env:
            env.reset(741000)
            home = env.truth()
            for condition in conditions()[1:]:
                delta = np.array(condition["delta"])
                env.reset(741000, object_xy=np.array(home.object_pose[:2]) + delta, goal_xy=np.array(home.goal_pose[:2]) + delta)
                truth = env.truth()
                np.testing.assert_allclose(np.array(truth.object_pose[:2]) - home.object_pose[:2], delta, atol=1e-7)
                np.testing.assert_allclose(np.array(truth.goal_pose[:2]) - home.goal_pose[:2], delta, atol=1e-7)
                self.assertAlmostEqual(np.linalg.norm(np.array(truth.object_pose[:2]) - truth.goal_pose[:2]),
                                       np.linalg.norm(np.array(home.object_pose[:2]) - home.goal_pose[:2]), places=7)
