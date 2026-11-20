import unittest
import numpy as np

from manipulation_lab.env import CubeEnv
from manipulation_lab.expert import ScriptedExpert
from manipulation_lab.specs import TaskSpec
from manipulation_lab.storage import verify_assets


class EnvironmentTests(unittest.TestCase):
    def test_assets_and_no_object_or_arm_weld(self):
        self.assertEqual(verify_assets()["status"], "PASS")
        with CubeEnv() as env:
            self.assertEqual(env.model.neq, 0)
            self.assertEqual(env.model.nmocap, 0)
            self.assertEqual(env.model.nu, 6)

    def test_observation_is_only_proprioception_without_renderer(self):
        with CubeEnv() as env:
            obs = env.reset(700000)
            self.assertEqual(set(obs), {"observation.state"})
            self.assertEqual(obs["observation.state"].shape, (6,))
            self.assertIsNone(env.renderer)

    def test_reset_reproducible_after_alternate_geometry(self):
        with CubeEnv() as env:
            env.reset(700000)
            original = env.truth()
            env.reset(700001, object_xy=[0.23, -0.02], goal_xy=[0.25, 0.06])
            env.reset(700000)
            np.testing.assert_array_equal(env.truth().object_pose, original.object_pose)
            np.testing.assert_array_equal(env.truth().goal_pose, original.goal_pose)

    def test_two_dimensional_or_nonfinite_action_rejected_without_mutation(self):
        with CubeEnv() as env:
            env.reset(700000)
            before = env.data.qpos.copy()
            for action in ([0, 0], [0, 0, 0, float("nan")], [2, 0, 0, 0]):
                with self.assertRaises(ValueError):
                    env.step(action)
                np.testing.assert_array_equal(env.data.qpos, before)
            self.assertEqual(env.step_count, 0)

    def test_bad_reset_and_initial_goal_rejected(self):
        with CubeEnv() as env:
            for xy in ([float("nan"), 0], [2, 0], [0.2]):
                with self.assertRaises(ValueError):
                    env.reset(1, object_xy=xy)
            with self.assertRaises(ValueError):
                env.reset(1, object_xy=[0.24, 0], goal_xy=[0.24, 0])

    def test_real_grasp_release_and_lift(self):
        for task in ("cube_lift", "cube_place"):
            with self.subTest(task=task), CubeEnv(TaskSpec(task=task)) as env:
                env.reset(700000)
                expert = ScriptedExpert(env.spec)
                while not env.tracker.success and env.step_count < env.spec.max_steps:
                    env.step(expert.action(env.truth(), env.target))
                self.assertTrue(env.tracker.success)
                self.assertTrue(env.tracker.lifted)
                if task == "cube_place":
                    self.assertTrue(env.truth().table_contact)
                    self.assertFalse(env.truth().fixed_contact)
                    self.assertFalse(env.truth().moving_contact)
                with self.assertRaises(RuntimeError):
                    env.step([0, 0, 0, -1])
