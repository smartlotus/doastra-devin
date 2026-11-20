"""The three serving-contract tests the G05R repair registers.

These are counterexample tests, not smoke tests. Each one fails on the exact
pre-repair behaviour:

* ``ObservationHistoryContract`` fails if the closed loop plans from the reset
  frame for the whole episode (the old code never pushed a new observation);
* ``SixActionExecutionContract`` fails if the loop regenerates every step and
  executes only ``chunk[0]`` (the old code never read
  ``executed_chunk_length``);
* ``TimeOriginContract`` fails if the KD target is taken lane-for-lane from the
  teacher's raw horizon (the old code never applied LeRobot's
  ``[n_obs_steps-1 : n_obs_steps-1+n_action_steps]`` slice).

Everything here is CPU-only: the simulator and the policy server are doubles, so
the contract is pinned without a GPU, MuJoCo or the teacher weights.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.deployment_efficiency import g05_protocol as protocol_mod  # noqa: E402
from research.deployment_efficiency import g05_rollout as rollout_mod  # noqa: E402

REPAIR_PROTOCOL = ROOT / 'reports/deployment_direction_20261004/G05R_PROTOCOL.json'

#: The registered serving numbers. Spelled out here so a silent protocol change
#: cannot make these tests vacuous.
N_OBS_STEPS = 2
HORIZON = 16
EXECUTED = 6


def minimal_protocol():
    """The smallest document that carries the serving-relevant contract."""
    return {
        'protocol_id': 'test-double',
        'information_contract': {'n_obs_steps': N_OBS_STEPS, 'n_cameras': 2,
                                 'state_dim': 5, 'horizon': HORIZON,
                                 'executed_chunk_length': EXECUTED},
    }


class _FakeCuda:
    @staticmethod
    def is_available():
        return False

    @staticmethod
    def manual_seed_all(seed):  # pragma: no cover - cuda is absent by construction
        raise AssertionError('the fake device is CPU')

    @staticmethod
    def synchronize():  # pragma: no cover - cuda is absent by construction
        raise AssertionError('the fake device is CPU')


class _FakeTorch:
    cuda = _FakeCuda()

    @staticmethod
    def manual_seed(seed):
        return None


class _FakeDevice:
    type = 'cpu'


class Frame:
    """An observation whose identity is its index in the episode."""

    __slots__ = ('index',)

    def __init__(self, index):
        self.index = int(index)

    def __repr__(self):  # pragma: no cover - debugging aid
        return f'Frame({self.index})'


class FakeEnv:
    def __init__(self, owner):
        self.owner = owner
        self.max_steps = 1000
        self.actions = []

    def step(self, action):
        self.actions.append(np.asarray(action).copy())
        owner = self.owner
        owner.t += 1
        observation = Frame(owner.t)
        truncated = owner.t >= self.max_steps
        return observation, 0.0, False, truncated, {}


class FakeBackend:
    """Deterministic PushT stand-in: the block never reaches the target."""

    def __init__(self):
        self.np = np
        self.torch = _FakeTorch()
        self.device = _FakeDevice()
        self.env = FakeEnv(self)
        self.t = 0

    def reset(self, condition, seed):
        self.t = 0
        self.env.actions = []
        return Frame(0)

    def truth(self, observation):
        return {'dxy': 0.5, 'yaw_error_deg': 45.0, 'block_xy': (0.0, 0.0),
                'target_xy': (0.0, 0.0), 'coverage': 0.0}


class FakeServer:
    """Records every window it is asked to plan from and every chunk it emits."""

    def __init__(self, protocol):
        self.protocol = protocol
        self.windows = []
        self.chunks = []

    def synchronize(self):
        return None

    def chunk(self, window):
        self.windows.append(tuple(frame.index for frame in window))
        generation = len(self.chunks)
        block = np.zeros((HORIZON, 2), dtype=np.float32)
        # lane k of generation g encodes (g, k); the executed action therefore
        # tells us both which generation produced it and which lane it came from.
        for lane in range(HORIZON):
            block[lane] = (generation * 100 + lane, generation * 100 + lane)
        self.chunks.append(block)
        return block


def unit():
    return {'condition_row': {'id': 'home', 'kind': 'home', 'delta': [0.0, 0.0]},
            'reset_seed': 7, 'inference_seed': 1000007}


class ObservationHistoryContract(unittest.TestCase):
    """Step k must plan from the observations the simulator actually produced."""

    def _run(self, max_steps):
        protocol = minimal_protocol()
        backend = FakeBackend()
        server = FakeServer(protocol)
        row = rollout_mod.rollout(backend, server, unit(), max_steps=max_steps,
                                  warmup=False)
        return backend, server, row

    def test_window_advances_with_the_simulator(self):
        # With executed_chunk_length=6 the loop plans at steps 0, 6 and 12, so 13
        # steps give three planning windows.
        _backend, server, row = self._run(13)
        self.assertEqual(row['steps'], 13)
        self.assertEqual(server.windows, [(0, 0), (5, 6), (11, 12)])

    def test_first_window_is_the_served_padding_not_a_repeat_forever(self):
        _backend, server, _row = self._run(13)
        self.assertEqual(server.windows[0], (0, 0))
        self.assertNotEqual(server.windows[0], server.windows[1],
                            'the history never advanced: the next plan still saw the '
                            'reset frame, which is the pre-repair defect')
        self.assertEqual(len(set(server.windows)), len(server.windows),
                         'every planning call must see a strictly newer window')

    def test_long_episode_keeps_advancing(self):
        _backend, server, _row = self._run(25)
        self.assertEqual(server.windows, [(0, 0), (5, 6), (11, 12), (17, 18), (23, 24)])

    def test_history_helper_behaviour(self):
        history = rollout_mod.History(2)
        history.reset(Frame(0))
        self.assertEqual([f.index for f in history.window()], [0, 0])
        history.push(Frame(1))
        self.assertEqual([f.index for f in history.window()], [0, 1])
        history.push(Frame(2))
        self.assertEqual([f.index for f in history.window()], [1, 2])
        history.push(Frame(3))
        self.assertEqual([f.index for f in history.window()], [2, 3])


class SixActionExecutionContract(unittest.TestCase):
    """One generation, then one environment step per served action."""

    def setUp(self):
        self.protocol = minimal_protocol()
        self.backend = FakeBackend()
        self.server = FakeServer(self.protocol)
        self.row = rollout_mod.rollout(self.backend, self.server, unit(),
                                       max_steps=18, warmup=False)

    def test_eighteen_steps_are_three_generations(self):
        self.assertEqual(self.row['steps'], 18)
        self.assertEqual(self.row['generations'], 3,
                         'the loop must not regenerate every step')
        self.assertEqual(len(self.server.chunks), 3)

    def test_executed_actions_are_the_served_slice_in_order(self):
        executed = [float(action[0]) for action in self.backend.env.actions]
        expected = [float(generation * 100 + lane)
                    for generation in range(3) for lane in range(EXECUTED)]
        self.assertEqual(executed, expected)

    def test_contract_is_read_from_the_protocol_not_hard_coded(self):
        # Same loop, a protocol that executes four actions: 12 steps -> 3 plans.
        protocol = minimal_protocol()
        protocol['information_contract']['executed_chunk_length'] = 4
        backend = FakeBackend()
        server = FakeServer(protocol)
        row = rollout_mod.rollout(backend, server, unit(), max_steps=12, warmup=False)
        self.assertEqual(row['generations'], 3)
        self.assertEqual(row['served_slice'], [0, 4])
        self.assertEqual([float(a[0]) for a in backend.env.actions],
                         [float(g * 100 + lane) for g in range(3) for lane in range(4)])

    def test_partial_final_chunk_is_not_refilled(self):
        # 8 steps: generation at 0 and at 6; the last two steps drain lanes 0..1
        # of the second chunk and the episode ends with four lanes unused.
        backend = FakeBackend()
        server = FakeServer(self.protocol)
        row = rollout_mod.rollout(backend, server, unit(), max_steps=8, warmup=False)
        self.assertEqual(row['steps'], 8)
        self.assertEqual(row['generations'], 2)
        self.assertEqual(len(backend.env.actions), 8)


class TimeOriginContract(unittest.TestCase):
    """Teacher served lanes and student lanes must share one time origin."""

    def setUp(self):
        self.protocol = minimal_protocol()

    def test_registered_slices(self):
        self.assertEqual(protocol_mod.serving_slice_teacher(self.protocol), (1, 7))
        self.assertEqual(protocol_mod.serving_slice_student(self.protocol), (0, 6))

    def test_teacher_served_equals_raw_full_one_through_seven(self):
        t = 100
        # The teacher's raw horizon lane k is the action for frame t-1+k.
        full = np.zeros((1, HORIZON, 2), dtype=np.float64)
        for lane in range(HORIZON):
            full[0, lane] = (t - 1 + lane, t - 1 + lane)
        served = protocol_mod.align_teacher_target(self.protocol, full)
        expected = np.stack([np.full(2, t + k) for k in range(EXECUTED)])[None, ...]
        self.assertEqual(served.shape, (1, EXECUTED, 2))
        self.assertTrue(np.array_equal(served, expected))
        self.assertTrue(np.array_equal(served[0], full[0, 1:7]))

    def test_lane_for_lane_alignment_is_detectably_wrong(self):
        t = 100
        full = np.zeros((1, HORIZON, 2), dtype=np.float64)
        for lane in range(HORIZON):
            full[0, lane] = (t - 1 + lane, t - 1 + lane)
        wrong = full[..., :EXECUTED, :]
        right = protocol_mod.align_teacher_target(self.protocol, full)
        self.assertFalse(np.array_equal(wrong, right))
        # The wrong target is the right one shifted by exactly one frame, which is
        # the defect the G05 DISTILLED arm was trained under: its lane k carried
        # the teacher's action for frame t-1+k while the student's lane k was
        # trained on the expert's action for frame t+k.
        self.assertTrue(np.allclose(wrong[0, 1:], right[0, :-1]))
        self.assertEqual(float(wrong[0, 0, 0]), float(t - 1))
        self.assertEqual(float(right[0, 0, 0]), float(t))

    def test_aligned_block_cannot_be_fed_a_full_horizon_silently(self):
        # The aligned target is [.., executed, 2]; a 16-lane array must be sliced
        # first, so the KD loss cannot compare mismatched lane counts by accident.
        full = np.zeros((2, HORIZON, 2))
        aligned = protocol_mod.align_teacher_target(self.protocol, full)
        self.assertEqual(aligned.shape, (2, EXECUTED, 2))

    def test_student_serves_its_leading_lanes(self):
        chunk = np.zeros((HORIZON, 2), dtype=np.float32)
        for lane in range(HORIZON):
            chunk[lane] = (200 + lane, 200 + lane)
        served, index = rollout_mod.served_actions(chunk, self.protocol)
        self.assertEqual(index, (0, EXECUTED))
        self.assertEqual([float(a[0]) for a in served], [200.0 + k for k in range(EXECUTED)])

    def test_served_actions_rejects_a_short_chunk(self):
        with self.assertRaises(ValueError):
            rollout_mod.served_actions(np.zeros((4, 2), dtype=np.float32), self.protocol)


class ServingContractRegistration(unittest.TestCase):
    """The frozen G05R document must agree with the code it binds."""

    def test_frozen_repair_protocol_matches_the_code_constants(self):
        if not REPAIR_PROTOCOL.is_file():
            self.skipTest(f'{REPAIR_PROTOCOL.name} has not been materialized yet')
        doc = protocol_mod.load_protocol(REPAIR_PROTOCOL)
        self.assertEqual(doc['protocol_id'], protocol_mod.REPAIR_PROTOCOL_ID)
        block = doc['serving_contract']
        self.assertEqual(block['version'], protocol_mod.SERVING_CONTRACT_VERSION)
        self.assertEqual(block['contract_tests'], protocol_mod.SERVING_CONTRACT_TESTS)
        self.assertEqual(doc['information_contract']['student_proprioception'],
                         'current_frame_only')
        self.assertEqual(protocol_mod.serving_slice_teacher(doc), (1, 7))
        self.assertEqual(protocol_mod.serving_slice_student(doc), (0, 6))
        labels = block['replay']['labels']
        self.assertTrue(labels and all(v == 'OLD_MISALIGNED_KD' for v in labels.values()))

    def test_a_drifted_serving_contract_is_rejected(self):
        if not REPAIR_PROTOCOL.is_file():
            self.skipTest(f'{REPAIR_PROTOCOL.name} has not been materialized yet')
        import copy
        doc = protocol_mod.load_protocol(REPAIR_PROTOCOL)
        broken = copy.deepcopy(doc)
        broken['serving_contract']['action_execution']['student_served_slice'] = '[1, 7)'
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)
        broken = copy.deepcopy(doc)
        broken['information_contract']['executed_chunk_length'] = 5
        with self.assertRaises(ValueError):
            protocol_mod.validate_protocol(broken)

    def test_legacy_protocol_still_validates(self):
        legacy = ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'
        if not legacy.is_file():
            self.skipTest('the frozen G05 protocol is not present')
        doc = protocol_mod.load_protocol(legacy)
        self.assertNotIn('serving_contract', doc)
        self.assertEqual(protocol_mod.serving_slice_teacher(doc), (1, 7))


if __name__ == '__main__':
    unittest.main()
