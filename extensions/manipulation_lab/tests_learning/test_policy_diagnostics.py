import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from diagnose_policy_20260923 import (
    AXES,
    chunk_indices,
    observation_only,
    reconstruct_command_targets,
    reconstruct_phases,
    axis_metrics,
    act_queue_contract,
)


class PolicyDiagnosticTests(unittest.TestCase):
    def test_action_chunks_are_aligned_and_tail_padding_is_explicit(self):
        indices, valid = chunk_indices(5, 3, 4)
        np.testing.assert_array_equal(indices, [3, 4, 4, 4])
        np.testing.assert_array_equal(valid, [True, True, False, False])

    def test_action_generating_phase_uses_previous_saved_post_action_phase(self):
        before, after = reconstruct_phases(["descend", "close", "lift", "lift"])
        self.assertEqual(before.tolist(), ["approach", "descend", "close", "lift"])
        self.assertEqual(after.tolist(), ["descend", "close", "lift", "lift"])

    def test_command_target_integrates_recorded_delta_from_reset_target(self):
        actions = np.asarray([[1.0, 0.0, -0.5, -1.0], [0.0, -0.25, 0.0, 1.0]])
        targets = reconstruct_command_targets(actions, initial_target=[0.2, -0.1, 0.08], max_delta=0.008)
        np.testing.assert_allclose(targets, [[.2, -.1, .08], [.208, -.1, .076], [.208, -.102, .076]])

    def test_student_inputs_drop_labels_and_non_observation_fields(self):
        expected = {
            "observation.state": object(),
            "observation.images.cam_top": object(),
            "observation.images.cam_side": object(),
        }
        batch = {**expected, "action": object(), "action_is_pad": object(), "object_pose": object()}
        self.assertEqual(observation_only(batch), expected)
        with self.assertRaises(ValueError):
            observation_only({"observation.state": object()})

    def test_empty_movement_group_is_null_not_zero(self):
        target = np.zeros((3, 4), dtype=float)
        pred = np.zeros((3, 4), dtype=float)
        metrics = axis_metrics(target, pred)
        self.assertEqual([row["axis"] for row in metrics], list(AXES))
        self.assertTrue(all(row["moving_n"] == 0 for row in metrics))
        self.assertTrue(all(row["moving_mae"] is None for row in metrics))
        self.assertTrue(all(row["moving_sign_accuracy"] is None for row in metrics))

    def test_frozen_act_queue_executes_four_offsets_and_resets(self):
        result = act_queue_contract()
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["first_four_match_chunk_offsets_0_to_3"])
        self.assertTrue(result["reset_discards_queue"])


if __name__ == "__main__":
    unittest.main()
