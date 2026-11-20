import unittest

import numpy as np

from research.ab_a.ledger import CounterLedger
from research.ab_a.proposals import JOINTS, ObservationWindow, PolicyFrame
from research.ab_a.random_delay import RandomDelay


def frame(control, value=None):
    pixel = control if value is None else value
    return PolicyFrame.capture(control, {
        "cam_top": np.full((224, 224, 3), pixel, dtype=np.uint8),
        "cam_side": np.zeros((224, 224, 3), dtype=np.uint8),
        **dict.fromkeys(JOINTS, float(pixel)),
    })


class RandomDelayTests(unittest.TestCase):
    def test_fresh_query_uses_delayed_two_frame_input_and_current_target_lane(self):
        windows = [ObservationWindow(frame(max(0, t-1)), frame(t)) for t in range(24)]
        agent = RandomDelay(lag_seed=221, policy_seed=109)
        ledger = CounterLedger()
        calls = []

        def predict(frames, rng):
            calls.append(tuple(int(item[JOINTS[0]]) for item in frames))
            return np.column_stack((np.arange(16, dtype=np.float32), np.full(16, len(calls), dtype=np.float32)))

        steps = [agent.step(window, predict, ledger, layout="diffusion16", source_id="teacher") for window in windows]
        self.assertEqual((steps[0].lag, steps[0].input_control, calls[0]), (0, 0, (0, 0)))
        self.assertEqual(ledger.query_count, len(windows))
        self.assertEqual(ledger.control_count, 0)
        self.assertLess(len(set(calls)), len(calls))
        self.assertTrue(any(step.lag == 5 for step in steps))
        for t, step in enumerate(steps):
            self.assertLessEqual(step.lag, min(t, 5))
            self.assertEqual((step.query_control, step.available_control), (t, t))
            self.assertEqual(step.input_control+step.lag, t)
            self.assertEqual(calls[t], (max(0, step.input_control-1), step.input_control))
            self.assertEqual(step.input_window_sha256, windows[step.input_control].observation_sha256)
            self.assertEqual(step.raw_lane, step.served_lane+1)
            self.assertEqual(step.action, (float(step.raw_lane), float(t+1)))

    def test_policy_rng_consumption_does_not_change_lag_draws(self):
        def rollout(draws):
            agent = RandomDelay(lag_seed=20, policy_seed=20)
            ledger = CounterLedger()

            def predict(frames, rng):
                rng.random(draws)
                return np.zeros((6, 2), dtype=np.float32)

            return [agent.step(ObservationWindow(frame(max(0, t-1)), frame(t)), predict, ledger,
                               layout="fte6", source_id="head").lag for t in range(12)]

        self.assertEqual(rollout(1), rollout(99))

    def test_rejects_inconsistent_history_before_charging_a_query(self):
        agent = RandomDelay(lag_seed=0, policy_seed=1)
        ledger = CounterLedger()

        def predict(frames, rng):
            return np.zeros((6, 2), dtype=np.float32)

        def step(previous, current):
            return agent.step(ObservationWindow(previous, current), predict, ledger, layout="fte6", source_id="head")

        with self.assertRaisesRegex(ValueError, "start at reset"):
            step(frame(0), frame(1))
        step(frame(0), frame(0))
        with self.assertRaisesRegex(ValueError, "shared frame"):
            step(frame(0, 90), frame(1))
        with self.assertRaisesRegex(ValueError, "consecutive"):
            step(frame(1), frame(2))
        self.assertEqual(ledger.query_count, 1)
        self.assertEqual(step(frame(0), frame(1)).query_control, 1)

    def test_invalid_prediction_stays_charged_and_cannot_replay(self):
        agent = RandomDelay(lag_seed=0, policy_seed=1)
        ledger = CounterLedger()
        reset = ObservationWindow(frame(0), frame(0))

        def predict(frames, rng):
            return np.full((6, 2), np.nan, dtype=np.float32)

        with self.assertRaises(ValueError):
            agent.step(reset, predict, ledger, layout="fte6", source_id="head")
        with self.assertRaisesRegex(RuntimeError, "ended"):
            agent.step(reset, predict, ledger, layout="fte6", source_id="head")
        self.assertEqual((ledger.query_count, ledger.invalid_count, ledger.control_count), (1, 1, 0))


if __name__ == "__main__":
    unittest.main()
