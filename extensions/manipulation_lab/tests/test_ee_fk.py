"""RC1 pilot feasibility gate, pinned by tests (CPU; mujoco via the lab venv)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from manipulation_lab.ee_fk import EeSiteFK  # noqa: E402

RECORDED = Path(__file__).resolve().parents[1] / "runs/expert/rc1_pairs_queue_a_20260930_002/episodes"


class EeFkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fk = EeSiteFK()

    def test_single_and_batch_shapes(self):
        state = np.array([0.05, -1.7, 1.7, 1.3, 0.0, 0.8])
        self.assertEqual(self.fk.site_xyz(state).shape, (3,))
        batch = np.stack([state, state])
        self.assertEqual(self.fk.site_xyz(batch).shape, (2, 3))
        self.assertTrue(np.allclose(self.fk.site_xyz(batch)[0],
                                    self.fk.site_xyz(state)))

    def test_jaw_channel_does_not_move_the_anchor(self):
        base = np.array([0.05, -1.7, 1.7, 1.3, 0.0, 0.2])
        closed = base.copy(); closed[5] = 0.8
        self.assertTrue(np.allclose(self.fk.site_xyz(base), self.fk.site_xyz(closed),
                                    atol=1e-12))

    def test_nonfinite_state_is_refused(self):
        with self.assertRaises(ValueError):
            self.fk.site_xyz(np.full(6, np.nan))

    def test_recorded_episode_fk_gate(self):
        import json

        episodes = sorted(RECORDED.glob("*")) if RECORDED.exists() else []
        if not episodes:
            self.skipTest("recorded RC1 episodes are not present in this checkout")
        from manipulation_lab.ee_fk import verify_against_episode

        verdict = json.loads((RECORDED.parents[1] / "reports/rc1_collection_freeze"
                              / "ee_fk_feasibility.json").read_text(encoding="utf8")) \
            if (RECORDED.parents[1] / "reports/rc1_collection_freeze"
                / "ee_fk_feasibility.json").exists() else None
        worst = 0.0
        for episode in episodes[:3]:
            worst = max(worst, verify_against_episode(episode / "trace.npz", self.fk)
                        ["max_error_m"])
        self.assertLess(worst, 5e-3, f"FK gate regression: worst {worst:.6f} m")


if __name__ == "__main__":
    unittest.main()
