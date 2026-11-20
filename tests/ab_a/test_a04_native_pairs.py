"""Bounded A04 collector fixtures without native physics or model calls."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from research.ab_a import a04_native_pairs as worker
from research.ab_a.native_interface import identity, sha
from research.ab_a.proposals import CAMERAS, JOINTS


def observation(step):
    return {**{camera: np.full((224, 224, 3), step % 256, dtype=np.uint8) for camera in CAMERAS},
            **{joint: float(step) for joint in JOINTS}}


def prepare(previous, current, *, previous_step, current_step):
    return [previous, current], identity([previous_step, current_step])


class FakeEnv:
    fail_branch = False
    early_success = False

    def __init__(self, scene, max_steps):
        self.max_steps = max_steps
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), body_pos=np.zeros((1, 3)))
        self.sign_home_xy = np.zeros(2)
        self.sign_body = self.mocap_id = 0
        self.branch_start = None

    def reset(self, seed):
        self.model.body_pos[0, :2] = self.sign_home_xy if self.target_xy is None else self.target_xy
        self.data = SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2), mocap_pos=np.zeros((1, 3)),
            mocap_quat=np.zeros((1, 4)), qacc_warmstart=np.zeros(2), time=0., act=np.zeros(0), ctrl=np.zeros(2))
        self.current_step = 0
        self.branch_start = None
        self.branch_first = None
        return observation(0), {}

    def success(self):
        return self.current_step >= (1 if self.early_success else (self.branch_start+8 if self.branch_start is not None else 1000))

    def step(self, action):
        if self.branch_start is not None and self.fail_branch:
            raise RuntimeError('simulated uncertain native control')
        self.data.mocap_pos[0, :2] = action
        self.data.qpos[:] = action
        self.data.time += .1
        self.current_step += 1
        return observation(self.current_step), 0., self.success(), False, {}

    def close(self):
        pass


class FakeCodec:
    def __init__(self):
        self.packets = {}
        self.restore_calls = 0

    def integration(self, env, mj):
        return np.r_[env.data.qpos, env.data.mocap_pos.ravel(), env.data.time]

    def capture(self, env, mj, history, pending, *, binding, query_rng, counters):
        return deepcopy((env.current_step, env.data, history, pending, binding, query_rng))

    def save(self, path, packet, *, max_bytes):
        path.write_bytes(str(packet[0]).encode())
        self.packets[path] = deepcopy(packet)
        return sha(path)

    def load(self, path, expected):
        assert sha(path) == expected
        return deepcopy(self.packets[path])

    def restore(self, env, mj, packet, *, binding):
        control, data, history, pending, expected, query_rng = packet
        assert binding == expected
        env.current_step, env.data = control, data
        env.branch_start = control
        self.restore_calls += 1
        return history, pending, {'query_rng': query_rng}


class FakePolicy:
    def chunk(self, frames, return_feature=True):
        control = frames[-1][JOINTS[0]]
        return np.zeros(266, np.float32), np.asarray([(.1+.01*control+.001*lane, .02) for lane in range(6)], np.float32)


class PairCollectorTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.evidence = Path(temp.name)
        self.spec = dict(run_id='fixture', binding='frozen', scene='unused', evidence_cap_bytes=8*1024**2,
            min_free_bytes=0, deadline_monotonic=time.monotonic()+100, active_seconds=100,
            action_bounds_m=[[.075, -.17], [.39, .17]], source_hashes={'6101': 'a'*64},
            roots=[dict(root_id='r0', reset_seed=7, condition='target_x_m020', target_offset_xy_m=[-.02, 0],
                        head=6101, policy_seed=80)],
            slots=[dict(cut_id=f'cut{i}', root_id='r0', order=i, control=control, head=6101, source_id='fte6101')
                   for i, control in enumerate((1, 7))],
            limits=dict(initial_controls=0, controls=40, capture_controls=8, branch_controls=32, physics_steps=2000,
                        resets=1, restores=4, renders=45, active_queries=20, optimizer_updates=0))
        FakeEnv.fail_branch = FakeEnv.early_success = False
        self.codec = FakeCodec()
        for item in (patch.object(worker, 'ambient', lambda: {'cpu': 'fixed', 'cuda0': 'fixed'}),
                     patch.object(worker, 'restore_rng', lambda value: self.assertEqual(value['cuda0'], 'fixed'))):
            item.start()
            self.addCleanup(item.stop)

    def run_worker(self):
        return worker.run(self.spec, self.evidence, FakeEnv, None, self.codec, {6101: FakePolicy()}, prepare, FakeEnv.success)

    def trace(self, name):
        with gzip.open(self.evidence / name, 'rt') as stream:
            return [json.loads(line) for line in stream]

    def test_shared_query_two_first_actions_and_identical_reference_query_clock(self):
        result = self.run_worker()
        self.assertEqual(result['status'], 'A04_PAIR_COLLECTION_COMPUTED')
        self.assertEqual([row['label'] for row in result['rows']], [0, 0])
        self.assertEqual(self.codec.restore_calls, 4)
        counts = result['counts']['counts']
        self.assertEqual((counts['capture_controls'], counts['branch_controls'], counts['controls']), (7, 32, 39))
        shared = [x for x in self.trace('capture_r0.jsonl.gz') if x['kind'] == 'query' and ':shared:' in x['plan']['plan_id']]
        self.assertEqual([x['plan']['queried_at'] for x in shared], [1, 7])
        for index, row in enumerate(result['rows']):
            self.assertEqual(len(row['features']), 52)
            old, new = [self.trace(row['branches'][name]['evidence']) for name in ('continue', 'replace')]
            self.assertEqual(old[0]['cut_identity'], new[0]['cut_identity'])
            first_old = next(x for x in old if x['kind'] == 'control')
            first_new = next(x for x in new if x['kind'] == 'control')
            self.assertEqual((first_old['lane'], first_new['lane']), (1, 0))
            self.assertNotEqual(first_old['action'], first_new['action'])
            old_queries = [(x['plan']['queried_at'], x['nonce']) for x in old if x['kind'] == 'query']
            new_queries = [(x['plan']['queried_at'], x['nonce']) for x in new if x['kind'] == 'query']
            self.assertEqual(old_queries, new_queries)
            self.assertEqual([clock for clock, _ in old_queries], [2+index*6, 8+index*6])
        self.assertEqual(result['rows'][0]['branches']['continue']['evidence_sha256'], sha(self.evidence / 'BRANCH_cut0_continue.jsonl.gz'))
        with self.assertRaises(FileExistsError):
            self.run_worker()

    def test_uncertain_native_effect_preserves_pending_and_stops_all_other_branches(self):
        FakeEnv.fail_branch = True
        result = self.run_worker()
        self.assertEqual(result['status'], 'A04_PAIR_COLLECTION_INCOMPLETE')
        self.assertEqual(result['counts']['pending'], 'cut0_continue:native:1')
        self.assertEqual(result['counts']['counts']['branch_controls'], 1)
        self.assertEqual(result['rows'][0]['branches']['continue']['status'], 'TECHNICAL_UNKNOWN')
        self.assertEqual(result['rows'][0]['branches']['replace']['status'], 'NOT_RUN')
        self.assertEqual([row['label'] for row in result['rows']], [None, None])
        self.assertEqual(self.codec.restore_calls, 1)

    def test_early_capture_terminal_preserves_both_planned_cut_slots(self):
        FakeEnv.early_success = True
        result = self.run_worker()
        self.assertEqual(len(result['rows']), 2)
        self.assertEqual(self.codec.restore_calls, 0)
        for row in result['rows']:
            self.assertIsNone(row['label'])
            self.assertIsNone(row['cut_identity'])
            self.assertIn('CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS', row['missing_reasons'])

    def test_branch_budget_does_not_borrow_unused_capture_allowance(self):
        self.spec['limits']['branch_controls'] = 1
        result = self.run_worker()
        self.assertEqual(result['counts']['counts']['branch_controls'], 1)
        self.assertEqual(result['rows'][0]['branches']['continue']['completed_controls'], 1)
        self.assertEqual(result['rows'][0]['branches']['continue']['status'], 'TECHNICAL_UNKNOWN')
        self.assertIn('branch_controls', result['failure'])

    def test_committed_collection_budget_can_be_opened_for_training_without_rewrite(self):
        self.spec['limits']['optimizer_updates'] = 2000
        result = self.run_worker()
        path = self.evidence / 'BUDGET.json'
        before = path.read_bytes()
        budget = worker.PairBudget(self.evidence, self.spec, resume=True)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(budget.counts, result['counts']['counts'])
        self.assertEqual(budget.counts['optimizer_updates'], 0)
        budget.reserve('fixture_training_update', optimizer_updates=1)
        budget.completed()
        self.assertEqual(budget.counts['optimizer_updates'], 1)
        self.assertEqual((budget.counts['capture_controls'], budget.counts['branch_controls']), (7, 32))


if __name__ == '__main__':
    unittest.main()
