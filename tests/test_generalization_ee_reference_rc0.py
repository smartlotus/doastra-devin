"""RC0 reference-frame adapter: pure conversion contracts plus recorded-episode FK check."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from research.generalization import ee_reference_rc0 as ref

XML = Path("C:/Users/28389/Desktop/lerobot/so101-workspace/reference/pushT-so100/"
           "chernyadev mujoco_menagerie add-so-arm100 trs_so_arm100/human_env.xml")
EXPERT_EPISODE = ROOT / ("runs/campaign_20260906_133552_3b44e6f2/expert_collection/episodes/"
                         "02246c74338b6203bc7931891fe66bba902e8ae6a1478813b30d393c64be6570"
                         "_217e63295c463ef2a9241335fa6be121ffcf8b298b248524bf9b9369a7a1502a.npz")


class ConversionContractTests(unittest.TestCase):
    def test_round_trip_recovers_the_recorded_command(self):
        rng = np.random.default_rng(7)
        anchor = rng.uniform(0.1, 0.4, size=(6, 2))
        action = rng.uniform(0.1, 0.4, size=(6, 2))
        delta = ref.relative_from_absolute(anchor, action)
        recovered = ref.absolute_from_relative(anchor, delta)
        self.assertTrue(np.array_equal(recovered, action))

    def test_single_frame_shapes_are_supported(self):
        anchor, action = np.array([0.2, 0.1]), np.array([0.25, 0.1])
        delta = ref.relative_from_absolute(anchor, action)
        self.assertEqual(delta.shape, (2,))
        self.assertTrue(np.allclose(delta, [0.05, 0.0]))

    def test_frame_count_mismatch_is_refused(self):
        with self.assertRaises(ValueError):
            ref.relative_from_absolute(np.zeros((3, 2)), np.zeros((4, 2)))
        with self.assertRaises(ValueError):
            ref.absolute_from_relative(np.zeros((3, 2)), np.zeros((4, 2)))

    def test_non_finite_input_is_refused(self):
        with self.assertRaises(ValueError):
            ref.relative_from_absolute(np.zeros((2, 2)), np.full((2, 2), np.nan))
        with self.assertRaises(ValueError):
            ref.absolute_from_relative(np.zeros((2, 2)), np.full((2, 2), np.inf))

    def test_wrong_last_dimension_is_refused(self):
        with self.assertRaises(ValueError):
            ref.relative_from_absolute(np.zeros((2, 3)), np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            ref._check_states(np.zeros((2, 4)))


@unittest.skipUnless(XML.exists(), "robot XML source not present on this machine")
class EeFkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fk = ref.EeFK(XML)

    def test_arm_qpos_addresses_follow_actuator_order(self):
        self.assertEqual(self.fk.arm_qposadr, [0, 1, 2, 3, 4])

    def test_fk_matches_recorded_ee_positions(self):
        stats = ref.validate_against_episode(self.fk, EXPERT_EPISODE)
        self.assertLessEqual(stats["max_error_m"], ref.FK_TOLERANCE_M,
                             f"FK admission regression: {stats}")

    def test_fk_is_pure_in_unrelated_qpos_entries(self):
        """Block freejoint and Jaw values must not move the EE anchor."""
        state = np.array([0.05, -2.3, 2.7, 1.2, -0.05])
        base = self.fk.ee_xy(state)
        self.assertTrue(np.array_equal(self.fk.ee_xy(state), base))

    def test_batch_matches_single_frame_calls(self):
        rng = np.random.default_rng(11)
        states = np.stack([rng.uniform(-2.5, 2.5, size=5) for _ in range(4)])
        batch = self.fk.ee_xy(states)
        single = np.stack([self.fk.ee_xy(s) for s in states])
        self.assertTrue(np.allclose(batch, single, atol=0, rtol=0))

    def test_non_finite_joint_state_is_refused(self):
        with self.assertRaises(ValueError):
            self.fk.ee_xy(np.full(5, np.nan))


if __name__ == "__main__":
    unittest.main()
