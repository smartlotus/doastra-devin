import unittest

import numpy as np

from research.ab_a import CounterLedger
from research.ab_a.proposals import JOINTS, ObservationWindow, PolicyFrame, query_proposal


def observation(value):
    return {
        "cam_top": np.full((224, 224, 3), value, dtype=np.uint8),
        "cam_side": np.zeros((224, 224, 3), dtype=np.uint8),
        **dict.fromkeys(JOINTS, 0.25),
        "target_xy": (0.2, 0.3),
    }


class ProposalTests(unittest.TestCase):
    def test_reset_requires_the_same_frame_and_later_window_requires_adjacency(self):
        reset = PolicyFrame.capture(0, observation(10))
        ObservationWindow(reset, reset)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ObservationWindow(PolicyFrame.capture(0, observation(20)), reset)
        with self.assertRaisesRegex(ValueError, "adjacent"):
            ObservationWindow(reset, PolicyFrame.capture(2, observation(20)))

    def test_native_diffusion_slice_is_aligned_to_control_and_preserves_raw_proposal(self):
        old = PolicyFrame.capture(10, observation(10))
        source = observation(20)
        current = PolicyFrame.capture(11, source)
        window = ObservationWindow(old, current)
        source["cam_top"][:] = 99
        raw = np.arange(32, dtype=np.float32).reshape(16, 2) / 100

        def predict(frames):
            self.assertEqual([f["cam_top"][0, 0, 0] for f in frames], [10, 20])
            self.assertNotIn("target_xy", frames[1])
            frames[1]["cam_top"][:] = 45
            return raw

        ledger = CounterLedger()
        proposal = query_proposal(
            predict, window, ledger, layout="diffusion16", source_id="teacher",
            plan_id="shadow", available_at=12, shadow=True,
        )
        self.assertTrue(proposal.shadow)
        self.assertEqual(proposal.raw_start_lane, 1)
        self.assertEqual(len(proposal.raw_actions), 16)
        self.assertEqual(proposal.plan.action_at(12), tuple(raw[2]))
        self.assertFalse(proposal.plan.legal_at(11))
        self.assertFalse(proposal.plan.legal_at(17))
        self.assertEqual(proposal.observation_sha256, window.observation_sha256)
        self.assertEqual(current.model_observation()["cam_top"][0, 0, 0], 20)
        self.assertEqual((ledger.query_count, ledger.shadow_query_count, ledger.control_count), (0, 1, 0))

    def test_fte_lanes_are_not_sliced_and_invalid_model_output_is_charged(self):
        reset = PolicyFrame.capture(0, observation(0))
        window = ObservationWindow(reset, reset)
        ledger = CounterLedger()
        kwargs = dict(layout="fte6", source_id="fte6101", plan_id="p0", available_at=0)
        raw = np.arange(12, dtype=np.float32).reshape(6, 2)
        proposal = query_proposal(lambda _: raw, window, ledger, **kwargs)
        self.assertEqual(proposal.plan.action_at(0), tuple(raw[0]))
        self.assertEqual(proposal.plan.action_at(5), tuple(raw[5]))
        raw[5, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            query_proposal(lambda _: raw, window, ledger, **kwargs)
        self.assertEqual((ledger.query_count, ledger.invalid_count, ledger.control_count), (2, 1, 0))
