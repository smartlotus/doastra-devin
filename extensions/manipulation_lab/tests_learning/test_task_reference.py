"""R1 task-reference contract: v1 must stay byte-identical, v2 adds exactly one channel."""
import unittest

import numpy as np
import torch

from manipulation_lab.dataset import (TASK_REFERENCE_CONTRACTS, ChunkDataset, normalize,
                                      verify_dataset)
from manipulation_lab.env import CubeEnv
from manipulation_lab.learning import TrainSpec, model
from manipulation_lab.storage import ROOT, file_hash, read_json

DATASET = ROOT / "datasets/learning_dev16_v1"
CONTRACT = "goal_position_v1"
FEATURE = TASK_REFERENCE_CONTRACTS[CONTRACT]["feature"]
V1_KEYS = {"observation.state", "observation.images.cam_top", "observation.images.cam_side", "action"}


class V1CompatibilityTests(unittest.TestCase):
    def test_default_spec_keeps_the_exact_v1_input_features(self):
        spec = TrainSpec(device="cpu")
        self.assertIsNone(spec.task_reference)
        policy = model(spec, 128)
        self.assertEqual(set(policy.config.input_features), {"observation.state",
                                                            "observation.images.cam_top",
                                                            "observation.images.cam_side"})
        self.assertEqual(policy.config.input_features["observation.state"].shape, (6,))

    def test_dataset_without_the_contract_returns_only_v1_keys(self):
        bundle = verify_dataset(DATASET)
        data = ChunkDataset(DATASET, "train", 4, bundle=bundle)
        batch = data.batch([(0, 0)], "cpu")
        self.assertEqual(set(batch) | {"action_is_pad"}, V1_KEYS | {"action_is_pad"})
        self.assertEqual(tuple(batch["observation.state"].shape), (1, 6))

    def test_channel_actually_changes_the_policy_architecture(self):
        # Regression guard: the first R1 attempt added a separate STATE feature that lerobot's
        # ACT silently ignored (identical parameter count), so the intervention never reached
        # the model. Any future contract must measurably change the consumed state vector.
        plain = sum(p.numel() for p in model(TrainSpec(device="cpu"), 128).parameters())
        channelled = sum(p.numel() for p in
                         model(TrainSpec(device="cpu", task_reference=CONTRACT), 128).parameters())
        self.assertNotEqual(plain, channelled)
        self.assertEqual(model(TrainSpec(device="cpu", task_reference=CONTRACT), 128)
                         .config.input_features["observation.state"].shape, (8,))


class V2ChannelTests(unittest.TestCase):
    def setUp(self):
        self.bundle = verify_dataset(DATASET)
        self.contract = TASK_REFERENCE_CONTRACTS[CONTRACT]
        self.spec = TrainSpec(device="cpu", task_reference=CONTRACT)

    def dataset(self, partition):
        return ChunkDataset(DATASET, partition, 4, bundle=self.bundle, task_reference=CONTRACT)

    def test_channel_is_concatenated_into_the_state_vector_with_fixed_constants(self):
        data = self.dataset("train")
        batch = data.batch([(0, 3), (1, 0)], "cpu")
        self.assertEqual(tuple(batch["observation.state"].shape), (2, 8))
        center, scale = np.array(self.contract["center"]), np.array(self.contract["scale"])
        expected = [(np.asarray(row["initial_goal"][:2]) - center) / scale
                    for row in (data.rows[0], data.rows[1])]
        np.testing.assert_allclose(batch["observation.state"].numpy()[:, 6:], np.asarray(expected), atol=1e-6)
        self.assertNotIn("observation.task_reference", batch)

    def test_concatenated_dims_come_from_each_partitions_own_episode_geometry(self):
        center, scale = np.array(self.contract["center"]), np.array(self.contract["scale"])
        for partition in ("train", "validation"):
            data = self.dataset(partition)
            batch = data.batch([(0, 0)], "cpu")
            expected = (np.asarray(data.rows[0]["initial_goal"][:2]) - center) / scale
            np.testing.assert_allclose(batch["observation.state"].numpy()[0, 6:], expected, atol=1e-6)
            self.assertEqual(tuple(batch["observation.state"].shape), (1, 8))

    def test_policy_consumes_the_widened_state_vector_and_predicts(self):
        policy = model(self.spec, 128)
        self.assertEqual(policy.config.input_features["observation.state"].shape, (8,))
        data = self.dataset("train")
        batch = data.batch([(0, 0)], "cpu")
        self.assertEqual(tuple(batch["observation.state"].shape), (1, 8))
        with torch.no_grad():
            prediction = policy.predict_action_chunk(batch)
        self.assertEqual(tuple(prediction.shape), (1, self.spec.chunk_size, 4))

    def test_unknown_contract_is_refused_and_research_accepts_valid_contract(self):
        with self.assertRaises(ValueError):
            TrainSpec(task_reference="goal_position_v2")
        # Research purpose accepts validated contracts (the exposure ladder uses
        # the frozen M1 recipe at research budgets; see
        # reports/m1_transport_20260925/experiment_003/PREREGISTRATION.md).
        spec = TrainSpec(task_reference=CONTRACT, purpose="research", updates=3000,
                         max_seconds=1800, resource_scope="shared_project")
        self.assertEqual(spec.task_reference, CONTRACT)

    def test_reference_accessor_matches_the_reset_geometry_and_truth(self):
        with CubeEnv() as env:
            env.reset(741001, goal_xy=[0.26, 0.04])
            accessor = np.asarray(env.model.body_pos[env.goal_body][:2])
            np.testing.assert_allclose(accessor, [0.26, 0.04], atol=1e-12)
            np.testing.assert_allclose(accessor, np.asarray(env.truth().goal_pose[:2]), atol=1e-12)

    def test_environment_file_has_not_drifted_from_the_frozen_contracts(self):
        # Regression guard: every bundle records the env.py hash, and evaluate() refuses a
        # mismatch. The R1 change must therefore never touch the environment file.
        current = file_hash(ROOT / "src/manipulation_lab/env.py")
        for name in ("c3_x_offset_20260924_001", "cube_place_cohort_a", "learning_dev16_v1"):
            bundle = read_json(ROOT / "datasets" / name / "bundle.json")["payload"]
            self.assertEqual(bundle["task_contract"]["environment"], current, name)


class NormalizeTests(unittest.TestCase):
    def test_normalize_extends_the_state_statistics_with_scene_constants(self):
        contract = TASK_REFERENCE_CONTRACTS[CONTRACT]
        stats = {"observation.state": {"mean": [0.] * 6, "std": [1.] * 6}}
        image = {"observation.images.cam_top": torch.zeros(1, 3, 128, 128),
                 "observation.images.cam_side": torch.zeros(1, 3, 128, 128)}
        batch = {"observation.state": torch.tensor([[0., 0., 0., 0., 0., 0., .23, .005]]), **image}
        result = normalize(batch, stats, contract)
        np.testing.assert_allclose(result["observation.state"].numpy()[:, 6:], [[0., 0.]], atol=1e-6)
        np.testing.assert_allclose(result["observation.state"].numpy()[:, :6], [[0.] * 6], atol=1e-6)
        plain = normalize({"observation.state": torch.zeros(1, 6), **image}, stats, None)
        self.assertEqual(tuple(plain["observation.state"].shape), (1, 6))
        with self.assertRaisesRegex(ValueError, "width"):
            normalize({"observation.state": torch.zeros(1, 6), **image}, stats, contract)
