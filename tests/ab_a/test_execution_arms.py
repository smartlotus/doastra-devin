"""Decision traces for the six A03 execution arms without model or physics calls."""
import math
from types import SimpleNamespace
import unittest

import numpy as np

from research.ab_a.execution_arms import ExecutionArm
from research.ab_a.pace_pusht import Calibration
from research.ab_a.proposals import JOINTS, ObservationWindow, PolicyFrame


def windows(count):
    frames = [PolicyFrame.capture(t, {
        'cam_top': np.full((224, 224, 3), t, dtype=np.uint8),
        'cam_side': np.zeros((224, 224, 3), dtype=np.uint8),
        **dict.fromkeys(JOINTS, float(t)),
    }) for t in range(count)]
    return [ObservationWindow(frames[max(0, t-1)], frame) for t, frame in enumerate(frames)]


def predictor(frames, rng):
    start = frames[-1][JOINTS[0]]
    noise = rng.random()
    return np.asarray([[start+lane*.01, noise] for lane in range(6)], dtype=np.float32)


def engine(arm, **kwargs):
    return ExecutionArm(arm, source_id='fixture-head', layout='fte6', policy_seed=109, **kwargs)


def rollout(arm, history, predict=predictor):
    result = []
    for window in history:
        due = arm.queries_due(window)
        decision = arm.decide(window, predict)
        assert due == tuple('shadow' if query.shadow else 'active' for query in decision.queries)
        arm.acknowledge(decision.control)
        result.append(decision)
    return result


class ExecutionArmTests(unittest.TestCase):
    def test_h6_h1_and_shadow_use_physical_query_clocks_and_same_active_rng(self):
        history = windows(13)
        h6, h1 = engine('H6'), engine('H1')
        shadow = engine('H6_shadow', shadow_seed=109, shadow_controls=range(13))
        baseline = rollout(h6, history)
        replanned = rollout(h1, history)
        observed = rollout(shadow, history)
        self.assertEqual([row.control for row in baseline if row.queries], [0, 6, 12])
        self.assertEqual([row.contributions[0].lane for row in baseline], [t % 6 for t in range(13)])
        self.assertEqual([row.contributions[0].lane for row in replanned], [0]*13)
        self.assertEqual([row.action for row in baseline], [row.action for row in observed])
        self.assertEqual([query for row in baseline for query in row.queries],
                         [query for row in observed for query in row.queries if not query.shadow])
        self.assertNotEqual(observed[0].queries[0].raw_actions, observed[0].queries[1].raw_actions)
        for arm, queries, shadow_queries in ((h6, 3, 0), (h1, 13, 0), (shadow, 3, 13)):
            self.assertEqual((arm.ledger.control_count, arm.ledger.query_count, arm.ledger.shadow_query_count),
                             (13, queries, shadow_queries))

    def test_te_matches_historical_float64_weighted_formula_and_startup(self):
        rows = rollout(engine('TE'), windows(10))
        chunks = [(row.control, np.asarray(row.queries[0].served_actions, dtype=np.float32)) for row in rows]
        for row in rows:
            numerator = np.zeros(2, dtype=np.float64)
            denominator = 0.0
            covering = []
            for start, chunk in chunks[:row.control+1]:
                lane = row.control-start
                if 0 <= lane < 6:
                    weight = math.exp(-.01 * max(0, row.control-start))
                    numerator += weight * chunk[lane].astype(np.float64)
                    denominator += weight
                    covering.append((start, lane, weight))
            np.testing.assert_array_equal(row.action, numerator/denominator)
            self.assertEqual([(item.input_control, item.lane, item.weight) for item in row.contributions],
                             [(start, lane, weight/denominator) for start, lane, weight in covering])

    def test_rde_keeps_physical_query_time_separate_from_history_anchor(self):
        history = windows(18)
        rows = rollout(engine('RDE', lag_seed=221), history)
        self.assertTrue(any(row.queries[0].lag > 0 for row in rows))
        for row in rows:
            query, = row.queries
            term, = row.contributions
            self.assertEqual(query.query_control, row.control)
            self.assertEqual(query.input_control+query.lag, row.control)
            self.assertEqual(query.input_window_sha256, history[query.input_control].observation_sha256)
            self.assertEqual(term.lane, query.lag)
            self.assertEqual(row.action, query.served_actions[term.lane])

    def test_pace_author_prefix_drives_real_query_timing_and_lane_selection(self):
        prefix_lengths = iter([2, 4, 6])
        calls = []

        def select_horizon(chunk, threshold, *, max_horizon, config, arms):
            calls.append((threshold, max_horizon, config.fps, tuple(arms)))
            return next(prefix_lengths)

        core = SimpleNamespace(PaceConfig=SimpleNamespace, select_horizon=select_horizon)
        calibration = Calibration('a'*64, .07, 4, 10)
        arm = engine('PACE', pace_core=core, pace_calibration=calibration)
        rows = rollout(arm, windows(8))
        self.assertEqual([row.control for row in rows if row.queries], [0, 2, 6])
        self.assertEqual([row.contributions[0].lane for row in rows], [0, 1, 0, 1, 2, 3, 0, 1])
        self.assertEqual([row.next_query_at for row in rows], [2, 2, 6, 6, 6, 6, 12, 12])
        self.assertTrue(rows[6].pace_schedule.fallback_h6)
        self.assertEqual(rows[2].pace_schedule.calibration_sha256, calibration.manifest_sha256)
        self.assertEqual(calls, [(.07, 6, 10., (slice(0, 2),))]*3)

    def test_requires_explicit_adapters_and_refuses_duplicate_or_failed_replay(self):
        for arm in ('RDE', 'PACE', 'H6_shadow'):
            with self.assertRaises(ValueError):
                engine(arm)
        reset, next_window = windows(2)
        h6 = engine('H6')
        h6.decide(reset, predictor)
        self.assertEqual(h6.ledger.control_count, 0)
        with self.assertRaisesRegex(RuntimeError, 'acknowledged'):
            h6.decide(reset, predictor)
        with self.assertRaises(ValueError):
            h6.acknowledge(1)
        h6.acknowledge(0)
        with self.assertRaises(ValueError):
            h6.acknowledge(0)
        self.assertEqual(h6.queries_due(next_window), ())

        bad = engine('H1')
        with self.assertRaises(ValueError):
            bad.decide(reset, lambda frames, rng: np.zeros((3, 2), dtype=np.float32))
        with self.assertRaisesRegex(RuntimeError, 'failed decision'):
            bad.decide(reset, predictor)
        self.assertEqual((bad.ledger.query_count, bad.ledger.invalid_count, bad.ledger.control_count), (1, 1, 0))


if __name__ == '__main__':
    unittest.main()
