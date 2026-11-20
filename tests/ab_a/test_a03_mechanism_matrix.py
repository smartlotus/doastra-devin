"""Small native-interface fixtures; no models, physics, cloud or provider calls."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np

from research.ab_a import a03_mechanism_matrix as worker
from research.ab_a.native_interface import array_sha, identity
from research.ab_a.pace_pusht import Calibration
from research.ab_a.proposals import CAMERAS, JOINTS


def observation(step):
    return {**{name: np.full((224, 224, 3), step, np.uint8) for name in CAMERAS},
            **{name: float(step) for name in JOINTS}}


def prepare(previous, current, *, previous_step, current_step):
    return [previous, current], identity([previous_step, current_step])


CORE = SimpleNamespace(PaceConfig=lambda **kwargs: SimpleNamespace(**kwargs),
                       select_horizon=lambda *args, **kwargs: 6)
CODEC = SimpleNamespace(integration=lambda env, mj: np.r_[env.data.qpos, env.data.time])


class FakeEnv:
    path = None
    fail_at = None
    all_same = False
    initial_success = False
    closed = False

    def __init__(self, scene, max_steps):
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), body_pos=np.zeros((1, 3)))
        self.sign_body, self.mocap_id, self.sign_home_xy = 0, 0, np.zeros(2)
        self.data = SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2), act=np.zeros(0),
            ctrl=np.zeros(2), mocap_pos=np.zeros((1, 3)), mocap_quat=np.zeros((1, 4)),
            qacc_warmstart=np.zeros(2), time=0.)
        self.current_step = 0
        self.calls = 0

    def reset(self, seed):
        assert json.loads(self.path.read_bytes())['pending'].endswith(':reset')
        self.current_step, self.data.time = 0, 0.
        self.data.qpos[:] = 0 if self.all_same else seed/1000
        self.data.mocap_pos[:] = 0
        return observation(0), {}

    def step(self, action):
        pending = json.loads(self.path.read_bytes())
        assert pending['pending'].endswith(':native')
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError('uncertain native effect')
        self.data.qpos = action.astype(np.float64)
        self.data.mocap_pos[0, :2] = action
        self.data.time += .1
        self.current_step += 1
        return observation(self.current_step), 0., False, False, dict(dxy=.1, dyaw=.2)

    def close(self):
        self.closed = True


class FakePolicy:
    invalid_lane = None
    fail = False
    deadline_after_query = False
    calls = 0

    def __init__(self, path):
        self.path = path

    def chunk(self, frames, return_feature):
        assert (self.path.parent / 'ROOTS_MATERIALIZED.json').exists()
        assert json.loads(self.path.read_bytes())['pending'].endswith((':active', ':shadow'))
        self.calls += 1
        if self.fail:
            raise RuntimeError('uncertain query')
        actions = np.full((6, 2), [.15, .01], np.float32)
        if self.invalid_lane is not None:
            actions[self.invalid_lane, 0] = .7
        return np.ones(266, np.float32), actions


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.evidence = self.root / 'evidence'
        self.evidence.mkdir()
        roots = [dict(root_id=f'r{i}', reset_seed=101+i, condition='home') for i in range(2)]
        units = [dict(unit_id=f'u{i}', root_id='r0', head=6101, arm=arm,
                      query_seed=7, shadow_seed=8, lag_seed=9, order=i)
                 for i, arm in enumerate(('H6_shadow', 'H6', 'H1'))]
        self.spec = dict(run_id='test', binding='frozen', roots=roots, units=units,
            forbidden_root_sha256=[], forbidden_seeds_ranges=[[1, 99]], max_controls=3,
            limits=dict(initial_controls=0, controls=9, physics_steps=450, resets=5,
                        renders=14, restores=0, active_queries=9, shadow_queries=3, optimizer_updates=0),
            action_bounds_m=[[.075, -.17], [.39, .17]], min_free_bytes=0, active_seconds=100,
            deadline_monotonic=time.monotonic()+100, scene='unused', evidence_cap_bytes=4*1024**2,
            stop_root=str(self.root))
        FakeEnv.path = self.evidence / 'BUDGET.json'
        FakeEnv.fail_at, FakeEnv.all_same, FakeEnv.initial_success = None, False, False
        FakePolicy.invalid_lane, FakePolicy.fail = None, False
        self.policy = FakePolicy(FakeEnv.path)
        self.patches = [patch.object(worker, 'ambient', lambda: {}),
                        patch.object(worker, 'calibrate', lambda *args: (Calibration('a'*64, .1, 24, 24), {}))]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def run_worker(self):
        return worker.run(self.spec, self.evidence, FakeEnv, None, CODEC,
                          {6101: self.policy, 6102: self.policy}, CORE, None, prepare,
                          lambda env: FakeEnv.initial_success)

    def result(self):
        return json.loads((self.evidence / 'AB_A_MECHANISM_RESULT.json').read_bytes())

    def test_materializes_all_roots_then_executes_exact_order_and_shadow_parity(self):
        (self.evidence / 'inputs').mkdir()
        (self.evidence / 'inputs' / 'pinned.json').write_text('{}')
        (self.evidence / 'WORKER_SPEC.json').write_text('{}')
        self.assertEqual(self.run_worker(), 0)
        result = self.result()
        self.assertEqual([r['unit_id'] for r in result['episodes']], ['u0', 'u1', 'u2'])
        self.assertEqual(result['counts']['counts']['controls'], 9)
        self.assertEqual(result['counts']['counts']['resets'], 5)
        self.assertEqual(result['counts']['counts']['active_queries'], 5)
        self.assertEqual(result['counts']['counts']['shadow_queries'], 3)
        self.assertIsNone(result['counts']['pending'])
        self.assertTrue(result['shadow_parity'][0]['equal'])
        self.assertEqual(result['episodes'][1]['component_events'],
                         dict(continue_old=2, replace=0, forced=1, shadow=0, invalid=0))
        self.assertEqual(len(list(self.evidence.glob('ROOT_*.npz'))), 2)
        with gzip.open(self.evidence / 'TRACE_u0.jsonl.gz', 'rt') as stream:
            rows = [json.loads(line) for line in stream]
        self.assertEqual(sum(row['kind'] == 'control' for row in rows), 3)
        self.assertEqual(rows[-1]['kind'], 'terminal')
        with self.assertRaises(FileExistsError):
            self.run_worker()

    def test_future_unexecuted_envelope_violation_is_retained_and_does_not_fail_episode(self):
        FakePolicy.invalid_lane = 5
        self.assertEqual(self.run_worker(), 0)
        self.assertEqual(self.result()['counts']['counts']['controls'], 9)
        with gzip.open(self.evidence / 'TRACE_u0.jsonl.gz', 'rt') as stream:
            queries = [json.loads(line) for line in stream if '"kind":"query"' in line]
        self.assertGreater(queries[0]['query']['raw_actions'][5][0], .39)

    def test_full_shard_compact_result_fits_local_budget(self):
        self.spec['roots'] = [dict(root_id=f'r{i}', reset_seed=101+i, condition='home') for i in range(24)]
        self.spec['units'] = [dict(unit_id=f'r{root}_{head}_{arm}', root_id=f'r{root}', head=head,
            arm=arm, query_seed=7, shadow_seed=8, lag_seed=9, order=order)
            for order, (root, head, arm) in enumerate((r, h, a) for r in range(6)
                for h in (6101, 6102) for a in ('H6', 'H1', 'TE', 'RDE', 'PACE', 'H6_shadow'))]
        self.spec['limits'].update(controls=216, physics_steps=10800, resets=96,
                                  renders=312, active_queries=216, shadow_queries=36)
        self.spec['modules'] = {f'module_{i}.py': 'a'*64 for i in range(50)}
        self.assertEqual(self.run_worker(), 0)
        result = self.result()
        self.assertEqual(len(result['episodes']), 72)
        self.assertEqual(len(result['roots']), 24)
        self.assertEqual(len(result['shadow_parity']), 12)
        self.assertLess((self.evidence/'AB_A_MECHANISM_RESULT.json').stat().st_size, 256*1024)

    def test_six_arm_execution_including_rde_records_authoritative_input_anchor(self):
        self.spec['max_controls'] = 7
        self.spec['units'] = [dict(unit_id=f'u{i}', root_id='r0', head=6101, arm=arm,
            query_seed=7, shadow_seed=8, lag_seed=9, order=i)
            for i, arm in enumerate(('PACE', 'RDE', 'TE', 'H1', 'H6_shadow', 'H6'))]
        self.spec['limits'].update(controls=42, physics_steps=2100, resets=8,
                                  renders=50, active_queries=42, shadow_queries=7)
        self.assertEqual(self.run_worker(), 0)
        result = self.result()
        self.assertEqual(result['counts']['counts']['controls'], 42)
        self.assertTrue(result['shadow_parity'][0]['equal'])
        with gzip.open(self.evidence / 'TRACE_u1.jsonl.gz', 'rt') as stream:
            records = [json.loads(line)['trace'] for line in stream if '"kind":"control"' in line]
        self.assertTrue(any(r['decision']['queries'][0]['lag'] for r in records))
        for record in records:
            binding = record['query_bindings'][0]
            anchor = binding['input_control']
            self.assertEqual(binding['raw_model_input_sha256'], identity([max(0, anchor-1), anchor]))

    def test_selected_illegal_action_is_valid_policy_failure_without_physics(self):
        FakePolicy.invalid_lane = 0
        self.assertEqual(self.run_worker(), 0)
        result = self.result()
        self.assertEqual(result['counts']['counts']['controls'], 0)
        self.assertTrue(all(row['status'] == 'VALID_POLICY_FAILURE' for row in result['episodes']))
        self.assertIsNone(result['counts']['pending'])

    def test_unknown_query_preserves_reservation_and_stops_remaining_units(self):
        FakePolicy.fail = True
        self.assertEqual(self.run_worker(), 1)
        result = self.result()
        self.assertEqual([row['status'] for row in result['episodes']], ['TECHNICAL_UNKNOWN', 'NOT_RUN', 'NOT_RUN'])
        self.assertTrue(result['counts']['pending'].endswith(':active'))
        self.assertEqual(result['counts']['counts']['controls'], 0)
        with self.assertRaises(FileExistsError):
            self.run_worker()

    def test_native_unknown_keeps_completed_prefix_and_precharged_effect(self):
        FakeEnv.fail_at = 2
        self.assertEqual(self.run_worker(), 1)
        result = self.result()
        self.assertEqual(result['episodes'][0]['controls'], 1)
        self.assertEqual(result['counts']['counts']['controls'], 2)
        self.assertTrue(result['counts']['pending'].endswith(':native'))

    def test_physical_root_collision_refuses_all_policy_calls(self):
        FakeEnv.all_same = True
        self.assertEqual(self.run_worker(), 1)
        self.assertEqual(self.policy.calls, 0)
        self.assertTrue(all(row['status'] == 'NOT_RUN' for row in self.result()['episodes']))
        self.assertIn('Physical root collision', self.result()['failure'])

    def test_initial_success_keeps_planned_denominator_and_no_query(self):
        FakeEnv.initial_success = True
        self.assertEqual(self.run_worker(), 0)
        self.assertEqual(self.policy.calls, 0)
        self.assertEqual([row['status'] for row in self.result()['episodes']], ['INVALID_INITIAL']*3)
        self.assertEqual(self.result()['units_planned'], 3)

    def test_deadline_after_completed_unit_keeps_prefix_and_not_run_suffix(self):
        original = worker.episode

        def finish_then_expire(*args):
            result = original(*args)
            args[2].spec['deadline_monotonic'] = 0
            return result

        with patch.object(worker, 'episode', finish_then_expire):
            self.assertEqual(self.run_worker(), 1)
        self.assertEqual([row['status'] for row in self.result()['episodes']],
                         ['VALID_POLICY_FAILURE', 'NOT_RUN', 'NOT_RUN'])
        self.assertIsNone(self.result()['counts']['pending'])

    def test_deadline_inside_current_unit_marks_unknown_and_preserves_known_query(self):
        original = worker.MatrixBudget.completed

        def finish_then_expire(budget):
            operation = budget.value['pending']
            original(budget)
            if operation.endswith(':active'):
                budget.spec['deadline_monotonic'] = 0

        with patch.object(worker.MatrixBudget, 'completed', finish_then_expire):
            self.assertEqual(self.run_worker(), 1)
        result = self.result()
        self.assertEqual([row['status'] for row in result['episodes']],
                         ['TECHNICAL_UNKNOWN', 'NOT_RUN', 'NOT_RUN'])
        self.assertEqual(result['counts']['counts']['active_queries'], 1)
        self.assertEqual(result['counts']['counts']['controls'], 0)
        self.assertIsNone(result['counts']['pending'])

    def test_stop_scoped_to_another_run_does_not_block_this_run(self):
        (self.root / 'STOP.json').write_text(json.dumps(dict(run_id='other')))
        self.assertEqual(self.run_worker(), 0)

    def test_scoped_stop_before_episode_prevents_all_policy_effects(self):
        (self.root / 'STOP.json').write_text(json.dumps(dict(run_id='test')))
        self.assertEqual(self.run_worker(), 1)
        self.assertEqual(self.policy.calls, 0)
        self.assertIn('USER_STOP', self.result()['failure'])


if __name__ == '__main__':
    unittest.main()
