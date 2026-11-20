"""R3 task-reference contract: goal_position_v1 and goal_object_position_v1 behaviour."""
import unittest

import numpy as np
import torch

from manipulation_lab.dataset import (TASK_REFERENCE_CONTRACTS, ChunkDataset, normalize,
                                      verify_dataset)
from manipulation_lab.learning import TrainSpec, model
from manipulation_lab.storage import ROOT

DATASET = ROOT / "datasets/learning_dev16_v1"
GOAL = "goal_position_v1"
R3 = "goal_object_position_v1"


class R3ContractTests(unittest.TestCase):
    def setUp(self):
        self.bundle = verify_dataset(DATASET)
        self.contract = TASK_REFERENCE_CONTRACTS[R3]
        self.spec = TrainSpec(device="cpu", task_reference=R3)

    def dataset(self, partition):
        return ChunkDataset(DATASET, partition, 4, bundle=self.bundle, task_reference=R3)

    def test_channel_actually_changes_the_policy_architecture(self):
        # Same regression guard as R1/R2: the widened state must reach the policy, not be a
        # separate feature that lerobot's ACT silently ignores.
        plain = sum(p.numel() for p in model(TrainSpec(device="cpu"), 128).parameters())
        goal_only = sum(p.numel() for p in
                        model(TrainSpec(device="cpu", task_reference=GOAL), 128).parameters())
        r3 = sum(p.numel() for p in model(self.spec, 128).parameters())
        self.assertNotEqual(plain, goal_only)
        self.assertNotEqual(goal_only, r3)
        self.assertEqual(model(self.spec, 128)
                         .config.input_features["observation.state"].shape, (10,))

    def test_goal_and_object_channels_are_concatenated_with_fixed_constants(self):
        data = self.dataset("train")
        batch = data.batch([(0, 3), (1, 0)], "cpu")
        self.assertEqual(tuple(batch["observation.state"].shape), (2, 10))
        center, scale = np.array(self.contract["center"]), np.array(self.contract["scale"])
        expected = [np.concatenate([np.asarray(row["initial_goal"][:2], dtype=np.float64),
                                    np.asarray(row["initial_object"][:2], dtype=np.float64)])
                    for row in (data.rows[0], data.rows[1])]
        np.testing.assert_allclose(batch["observation.state"].numpy()[:, 6:],
                                   (np.asarray(expected) - center) / scale, atol=1e-6)
        self.assertNotIn("observation.task_reference", batch)

    def test_policy_consumes_the_widened_state_vector_and_predicts(self):
        policy = model(self.spec, 128)
        data = self.dataset("train")
        batch = data.batch([(0, 0)], "cpu")
        self.assertEqual(tuple(batch["observation.state"].shape), (1, 10))
        with torch.no_grad():
            prediction = policy.predict_action_chunk(batch)
        self.assertEqual(tuple(prediction.shape), (1, self.spec.chunk_size, 4))

    def test_goal_contract_values_are_unchanged_by_the_row_fields_generalisation(self):
        data = ChunkDataset(DATASET, "train", 4, bundle=self.bundle, task_reference=GOAL)
        batch = data.batch([(0, 3)], "cpu")
        center, scale = np.array(TASK_REFERENCE_CONTRACTS[GOAL]["center"]), \
            np.array(TASK_REFERENCE_CONTRACTS[GOAL]["scale"])
        expected = (np.asarray(data.rows[0]["initial_goal"][:2], dtype=np.float64) - center) / scale
        np.testing.assert_allclose(batch["observation.state"].numpy()[0, 6:8], expected, atol=1e-6)
        self.assertEqual(tuple(batch["observation.state"].shape), (1, 8))

    def test_missing_geometry_is_refused(self):
        first_train_id = self.bundle["splits"]["train"][0]
        broken = dict(self.bundle)
        broken["episodes"] = [{**row, "initial_object": []} if row["id"] == first_train_id else row
                              for row in self.bundle["episodes"]]
        with self.assertRaises(ValueError):
            ChunkDataset(DATASET, "train", 4, bundle=broken, task_reference=R3)


class R3NormalizeTests(unittest.TestCase):
    def test_normalize_extends_the_state_statistics_with_scene_constants(self):
        contract = TASK_REFERENCE_CONTRACTS[R3]
        stats = {"observation.state": {"mean": [0.] * 6, "std": [1.] * 6}}
        image = {"observation.images.cam_top": torch.zeros(1, 3, 128, 128),
                 "observation.images.cam_side": torch.zeros(1, 3, 128, 128)}
        center = torch.tensor(list(contract["center"]))
        batch = {"observation.state": torch.cat([torch.zeros(1, 6), center.reshape(1, 4)], dim=1), **image}
        result = normalize(batch, stats, R3)
        self.assertEqual(tuple(result["observation.state"].shape), (1, 10))
        np.testing.assert_allclose(result["observation.state"].numpy()[:, 6:], [[0.] * 4], atol=1e-6)
        np.testing.assert_allclose(result["observation.state"].numpy()[:, :6], [[0.] * 6], atol=1e-6)
        plain = normalize({"observation.state": torch.zeros(1, 6), **image}, stats, None)
        self.assertEqual(tuple(plain["observation.state"].shape), (1, 6))
        with self.assertRaisesRegex(ValueError, "width"):
            normalize({"observation.state": torch.zeros(1, 6), **image}, stats, R3)


if __name__ == "__main__":
    unittest.main()
