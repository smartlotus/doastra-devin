"""M1 transport-enrichment reset profile: contract tests only.

The M1 profile is a single-factor change relative to c3_x_offset_v1: only the
object-to-goal x displacement distribution is enlarged (the binding workspace
x range [0.17, 0.29] admits more displacement toward -x than +x). Object xy,
goal y sampling order and seed-parity sign convention stay identical so the
resulting datasets remain comparable. Nothing here collects, trains or renders.
"""
import unittest

import numpy as np

from manipulation_lab.runner import reset_for_profile


class RecordingEnv:
    """Stub environment that only records the reset the runner requests."""

    def __init__(self):
        self.calls = []

    def reset(self, seed, **geometry):
        self.calls.append((seed, geometry))
        return {"seed": seed, "geometry": geometry}


M1_SEEDS = [876000, 876001, 876002, 876003, 876010, 876011]


class M1ResetProfileTests(unittest.TestCase):
    def test_geometry_matches_c3_sampling_except_the_x_displacement(self):
        for seed in M1_SEEDS:
            with self.subTest(seed=seed):
                env = RecordingEnv()
                reset_for_profile(env, seed, "m1_transport_v1")
                self.assertEqual(len(env.calls), 1)
                requested, geometry = env.calls[0]
                self.assertEqual(requested, seed)
                self.assertEqual(set(geometry), {"object_xy", "goal_xy"})
                rng = np.random.default_rng(seed)
                object_xy = np.array([.24, 0.]) + rng.uniform(-.008, .008, 2)
                goal_y = np.array([.24, .065]) + rng.uniform(-.008, .008, 2)
                np.testing.assert_allclose(geometry["object_xy"], object_xy, atol=1e-12)
                self.assertAlmostEqual(geometry["goal_xy"][1], goal_y[1], places=12)

    def test_x_displacement_is_enlarged_toward_minus_x_only(self):
        for seed in M1_SEEDS:
            with self.subTest(seed=seed):
                env = RecordingEnv()
                reset_for_profile(env, seed, "m1_transport_v1")
                geometry = env.calls[0][1]
                dx = geometry["goal_xy"][0] - geometry["object_xy"][0]
                if seed % 2 == 0:
                    # +x keeps the proven c3 displacement: the carrying reach
                    # boundary measured in runs _001/_002 is radial and goal_y
                    # dependent, so +x enlargement is unsafe.
                    self.assertAlmostEqual(dx, .030, places=12)
                else:
                    self.assertLessEqual(dx, -.050 + 1e-12)
                    self.assertGreaterEqual(dx, -.060 - 1e-12)

    def test_every_m1_reset_stays_inside_the_development_workspace(self):
        for seed in range(876000, 876020):
            with self.subTest(seed=seed):
                env = RecordingEnv()
                reset_for_profile(env, seed, "m1_transport_v1")
                object_xy = env.calls[0][1]["object_xy"]
                goal_xy = env.calls[0][1]["goal_xy"]
                for point in (object_xy, goal_xy):
                    self.assertGreaterEqual(point[0], .17)
                    self.assertLessEqual(point[0], .29)
                    self.assertGreaterEqual(point[1], -.08)
                    self.assertLessEqual(point[1], .09)
                self.assertGreaterEqual(float(np.linalg.norm(object_xy - goal_xy)), .045)

    def test_m1_resets_are_deterministic_per_seed(self):
        first, second = RecordingEnv(), RecordingEnv()
        reset_for_profile(first, 876004, "m1_transport_v1")
        reset_for_profile(second, 876004, "m1_transport_v1")
        np.testing.assert_allclose(first.calls[0][1]["object_xy"], second.calls[0][1]["object_xy"])
        np.testing.assert_allclose(first.calls[0][1]["goal_xy"], second.calls[0][1]["goal_xy"])

    def test_c3_profile_is_unchanged_by_the_m1_addition(self):
        for seed in (875120, 875121):
            with self.subTest(seed=seed):
                env = RecordingEnv()
                reset_for_profile(env, seed, "c3_x_offset_v1")
                geometry = env.calls[0][1]
                dx = geometry["goal_xy"][0] - geometry["object_xy"][0]
                self.assertAlmostEqual(abs(dx), .030, places=12)

    def test_unknown_reset_profile_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown expert reset profile"):
            reset_for_profile(RecordingEnv(), 876000, "m1_y_offset_v1")


if __name__ == "__main__":
    unittest.main()
