from dataclasses import replace
import subprocess
import sys
import unittest

from manipulation_lab.specs import SuccessTracker, TaskSpec, Truth


def held(z=0.065):
    return Truth((0.24, 0.05, z, 1, 0, 0, 0), (0.24, 0.05, 0.012, 1, 0, 0, 0),
                 (0.24, 0.05, z, 1, 0, 0, 0), 0., 0., True, True, False, False)


def placed():
    return replace(held(0.012), ee_pose=(0.24, 0.05, 0.085, 1, 0, 0, 0),
                   fixed_contact=False, moving_contact=False, table_contact=True, jaw_open=True)


class SuccessTests(unittest.TestCase):
    def test_import_is_inert(self):
        result = subprocess.run([sys.executable, "-B", "-c",
                                 "import manipulation_lab; import sys; assert 'mujoco' not in sys.modules; assert 'torch' not in sys.modules"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_release_and_hold_are_required(self):
        tracker = SuccessTracker(TaskSpec())
        for _ in range(10):
            self.assertFalse(tracker.update(held()))
        for _ in range(4):
            self.assertFalse(tracker.update(placed()))
        self.assertTrue(tracker.update(placed()))

    def test_pushed_or_initially_placed_cube_is_not_success(self):
        tracker = SuccessTracker(TaskSpec())
        for _ in range(20):
            self.assertFalse(tracker.update(placed()))

    def test_single_finger_or_ballistic_lift_is_not_grasp(self):
        for floating in (replace(held(), fixed_contact=False), replace(held(), moving_contact=False),
                         replace(held(), fixed_contact=False, moving_contact=False)):
            tracker = SuccessTracker(TaskSpec())
            tracker.update(floating)
            for _ in range(6):
                self.assertFalse(tracker.update(placed()))

    def test_false_placement_conditions(self):
        cases = {
            "held": replace(placed(), fixed_contact=True),
            "closed": replace(placed(), jaw_open=False),
            "unsupported": replace(placed(), table_contact=False),
            "moving": replace(placed(), linear_speed=0.2),
            "spinning": replace(placed(), angular_speed=2),
            "not_retreated": replace(placed(), ee_pose=placed().object_pose),
            "wrong_goal": replace(placed(), goal_pose=(0.3, 0.05, 0.012, 1, 0, 0, 0)),
            "nonfinite": replace(placed(), linear_speed=float("nan")),
        }
        for label, truth in cases.items():
            with self.subTest(label=label):
                tracker = SuccessTracker(TaskSpec())
                tracker.update(held())
                for _ in range(6):
                    self.assertFalse(tracker.update(truth))

    def test_stability_must_be_consecutive(self):
        tracker = SuccessTracker(TaskSpec())
        tracker.update(held())
        for _ in range(4):
            tracker.update(placed())
        tracker.update(replace(placed(), linear_speed=0.2))
        self.assertFalse(tracker.update(placed()))
        self.assertEqual(tracker.stable_steps, 1)

    def test_lift_requires_stable_bilateral_grasp(self):
        tracker = SuccessTracker(TaskSpec(task="cube_lift"))
        for _ in range(4):
            self.assertFalse(tracker.update(held()))
        self.assertTrue(tracker.update(held()))

    def test_bad_specs(self):
        for options in ({"task": "stack"}, {"control_hz": 20}, {"max_steps": 500},
                        {"max_delta": float("nan")}, {"cube_mass": -1}, {"image_size": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                TaskSpec(**options)
