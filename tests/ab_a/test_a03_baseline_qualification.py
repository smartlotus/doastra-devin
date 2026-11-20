"""Native-cost boundary tests using no model, MuJoCo or provider calls."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import numpy as np

from research.ab_a import a03_baseline_qualification as worker
from research.ab_a.native_interface import Budget, array_sha, identity, sha
from research.ab_a.pace_pusht import Calibration
from research.ab_a.proposals import CAMERAS, JOINTS


def observation(step):
    return {**{name: np.full((224, 224, 3), step, np.uint8) for name in CAMERAS},
            **{name: float(step) for name in JOINTS}}


def prepare(previous, current, *, previous_step, current_step):
    assert previous_step == max(0, current_step-1)
    return [previous, current], identity(dict(previous=previous_step, current=current_step,
        images=[array_sha(frame['cam_top']) for frame in (previous, current)]))


CORE = SimpleNamespace(PaceConfig=lambda **kwargs: SimpleNamespace(**kwargs),
                       select_horizon=lambda *args, **kwargs: 6)
CODEC = SimpleNamespace(integration=lambda env, mj: np.concatenate(
    [env.data.qpos, env.data.qvel, env.data.mocap_pos.ravel(), [env.data.time]]))


class FakeEnv:
    instances = []
    budget_path = None
    fail_step = False
    fail_at = 0
    terminal_after = 1000

    def __init__(self, scene, max_steps):
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002), body_pos=np.zeros((1, 3)))
        self.data = SimpleNamespace(qpos=np.zeros(2), qvel=np.zeros(2), mocap_pos=np.zeros((1, 3)), time=0.)
        self.sign_body, self.mocap_id, self.sign_home_xy = 0, 0, np.zeros(2)
        self.current_step, self.calls, self.closed = 0, 0, False
        self.instances.append(self)

    def reset(self, seed):
        assert seed == 46005 and self.target_xy is None
        assert json.loads(self.budget_path.read_bytes())['pending'].endswith(':reset')
        return observation(0), {}

    def step(self, action):
        pending = json.loads(self.budget_path.read_bytes())
        assert pending['pending'].endswith(':native')
        assert pending['counts']['physics_steps'] == pending['counts']['controls']*50
        self.calls += 1
        if self.fail_step or self.calls == self.fail_at:
            raise RuntimeError('injected uncertain native failure')
        self.data.mocap_pos[0, :2] = action
        self.data.qpos = action.astype(np.float64)
        self.data.time += .1
        self.current_step += 1
        return observation(self.current_step), 0., self.current_step >= self.terminal_after, False, dict(dxy=.1, dyaw=.2)

    def close(self):
        self.closed = True


class FakePolicy:
    def __init__(self, path, invalid=False):
        self.path, self.invalid = path, invalid

    def chunk(self, frames, return_feature):
        assert return_feature
        assert json.loads(self.path.read_bytes())['pending'].endswith((':active', ':shadow'))
        step = frames[-1][JOINTS[0]]
        actions = np.asarray([[.15 + .001*step + lane*.002, .01] for lane in range(6)], np.float32)
        if self.invalid:
            actions[5, 0] = .7
        return np.full(266, step, np.float32), actions


class QualificationTests(unittest.TestCase):
    def test_renderer_revision_is_explicit_and_rebuilds_before_first_observation(self):
        calls = []
        class Context:
            def make_current(self):
                calls.append('current')
        class Renderer:
            def __init__(self, model, **kwargs):
                self._gl_context = Context()
                calls.append(('create', model.vis.quality.offsamples, kwargs))
            def close(self):
                calls.append('close')
        class Env:
            def __init__(self):
                self.width = self.height = 224
                self.model = SimpleNamespace(vis=SimpleNamespace(quality=SimpleNamespace(offsamples=4)))
                self.renderer = Renderer(self.model)
            def get_observation(self):
                calls.append('render')
                return {'fixture': 1}
        gl = SimpleNamespace(GL_DITHER=1, GL_MULTISAMPLE=2,
                             glDisable=lambda flag: calls.append(('disable', flag)),
                             glFinish=lambda: calls.append('finish'))
        with patch.dict(sys.modules, {'OpenGL': SimpleNamespace(GL=gl), 'OpenGL.GL': gl}):
            self.assertIs(worker.renderer_environment(Env, None, None), Env)
            revised = worker.renderer_environment(Env, SimpleNamespace(Renderer=Renderer),
                dict(offsamples=0, dither=False, multisample=False, finish=True))()
            self.assertEqual(revised.get_observation(), {'fixture': 1})
        self.assertEqual(calls[1], 'close')
        self.assertEqual(calls[2][1], 0)
        self.assertLess(calls.index(('disable', 1)), calls.index('render'))
        with self.assertRaises(ValueError):
            worker.renderer_environment(Env, None, {'offsamples': 0})

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.evidence = self.root / 'evidence'
        self.evidence.mkdir()
        self.spec = dict(run_id='fixture', binding='frozen', limits=worker.LIMITS.copy(),
            branch_controls=24, reset_seed=46005, active_seconds=1800,
            policy_seed=93001, shadow_seed=94001, lag_seed=95001,
            action_bounds_m=[[.075, -.17], [.39, .17]], scene='unused', min_free_bytes=0,
            deadline_monotonic=time.monotonic()+1800)
        FakeEnv.instances, FakeEnv.fail_step, FakeEnv.fail_at, FakeEnv.terminal_after = [], False, 0, 1000
        FakeEnv.budget_path = self.evidence / 'BUDGET.json'
        self.ambient = patch.object(worker, 'ambient', lambda: {'rng': 'unchanged'})
        self.ambient.start()
        self.addCleanup(self.ambient.stop)

    def training(self):
        root = self.root / 'training'
        root.mkdir()
        rows = []
        for index in range(24):
            array = np.asarray([[.1, 0], [.2, 0], [.3, 0], [99, 99]], np.float32)
            path = root / f'{index}.npy'
            np.save(path, array)
            rows.append(dict(episode_id=index, split='train', file=path.name, bytes=path.stat().st_size,
                             sha256=sha(path), steps=3))
        self.spec.update(calibration_root=str(root), calibration_manifest=rows)

        def calibrate(arrays, **kwargs):
            arrays = list(arrays)
            self.assertEqual(len(arrays), 24)
            self.assertTrue(all(value.shape == (3, 2) and np.max(value) < 1 for value in arrays))
            self.assertEqual(kwargs['percentile'], 5.)
            self.assertEqual(vars(kwargs['config']), {key: value for key, value in worker.SETTINGS.items() if key != 'percentile'})
            return dict(threshold=.1, num_episodes_analyzed=24, num_segments_analyzed=24)
        return SimpleNamespace(calibrate=calibrate)

    def test_all_twelve_native_episodes_charge_queries_not_controls_and_shadow_is_inert(self):
        calibration = self.training()
        policies = {seed: FakePolicy(FakeEnv.budget_path) for seed in (6101, 6102)}
        code = worker.run(self.spec, self.evidence, FakeEnv, None, CODEC, policies,
                          CORE, calibration, prepare, lambda env: False)
        self.assertEqual(code, 0)
        result = json.loads((self.evidence / 'AB_A_BASELINE_RESULT.json').read_bytes())
        self.assertEqual(result['counts']['counts'], dict(controls=288, physics_steps=14400,
            resets=12, renders=300, restores=0, active_queries=168, shadow_queries=48, optimizer_updates=0))
        self.assertIsNone(result['counts']['pending'])
        self.assertEqual(len(result['episodes']), 12)
        journals = list(self.evidence.glob('TRACE_*.jsonl'))
        self.assertEqual(len(journals), 12)
        self.assertEqual(sum(len(path.read_bytes().splitlines()) for path in journals), 288)
        self.assertTrue(all(pair['equal'] for pair in result['shadow_parity']))
        self.assertTrue(all(env.closed for env in FakeEnv.instances))
        row = json.loads((self.evidence / 'EPISODE_6101_RDE.json').read_bytes())
        self.assertTrue(any(step['decision']['queries'][0]['lag'] > 0 for step in row['trace']))
        for step in row['trace']:
            query = step['decision']['queries'][0]
            query_record = step['query_records'][0]
            self.assertEqual(query_record['raw_model_input_sha256'], prepare(
                observation(max(0, query['input_control']-1)), observation(query['input_control']),
                previous_step=max(0, query['input_control']-1), current_step=query['input_control'])[1])

    def test_out_of_envelope_candidate_keeps_query_unknown_without_any_physics(self):
        budget = Budget(self.evidence, self.spec, False)
        env = FakeEnv('unused', 1000)
        with self.assertRaisesRegex(ValueError, 'envelope'):
            worker.episode(self.spec, self.evidence, budget, env, None, CODEC,
                FakePolicy(FakeEnv.budget_path, invalid=True), 6101, 'H6', CORE,
                Calibration('a'*64, .1, 24, 24), prepare, lambda env: False)
        self.assertEqual(env.calls, 0)
        self.assertEqual(budget.counts['controls'], 0)
        self.assertEqual(budget.counts['active_queries'], 1)
        self.assertTrue(budget.value['pending'].endswith(':active'))

    def test_uncertain_native_failure_keeps_precharged_fifty_substeps_and_cannot_replay(self):
        budget = Budget(self.evidence, self.spec, False)
        FakeEnv.fail_at = 2
        env = FakeEnv('unused', 1000)
        with self.assertRaisesRegex(RuntimeError, 'uncertain native failure'):
            worker.episode(self.spec, self.evidence, budget, env, None, CODEC,
                FakePolicy(FakeEnv.budget_path), 6101, 'H6', CORE,
                Calibration('a'*64, .1, 24, 24), prepare, lambda env: False)
        self.assertEqual((env.calls, budget.counts['controls'], budget.counts['physics_steps']), (2, 2, 100))
        journal = (self.evidence / 'TRACE_6101_H6.jsonl').read_bytes().splitlines()
        self.assertEqual(len(journal), 1)
        self.assertEqual(json.loads(journal[0])['trace']['control'], 0)
        self.assertTrue(budget.value['pending'].endswith(':native'))
        with self.assertRaisesRegex(ValueError, 'UNKNOWN'):
            Budget(self.evidence, self.spec, True)

    def test_genuine_early_terminal_is_preserved_for_all_arms_and_shadow_pair(self):
        calibration = self.training()
        FakeEnv.terminal_after = 2
        policies = {seed: FakePolicy(FakeEnv.budget_path) for seed in (6101, 6102)}
        worker.run(self.spec, self.evidence, FakeEnv, None, CODEC, policies,
                   CORE, calibration, prepare, lambda env: env.current_step >= 2)
        result = json.loads((self.evidence / 'AB_A_BASELINE_RESULT.json').read_bytes())
        self.assertEqual(result['counts']['counts']['controls'], 24)
        self.assertEqual(result['counts']['counts']['shadow_queries'], 4)
        self.assertTrue(all(row['terminated'] and row['native_controls'] == 2 for row in result['episodes']))

    def test_calibration_rejects_nontraining_split_before_opening_it(self):
        calibration = self.training()
        self.spec['calibration_manifest'][0]['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'train-only'):
            worker.calibrate(self.spec, self.evidence, CORE, calibration)
        self.assertFalse((self.evidence / 'CALIBRATION.json').exists())

    def test_dictionary_manifest_binds_whole_source_identity(self):
        calibration = self.training()
        self.spec['calibration_manifest'] = dict(episodes=self.spec['calibration_manifest'],
            source_manifest_sha256='a'*64, config=worker.SETTINGS, code_sha256={'core.py': 'b'*64})
        value, record = worker.calibrate(self.spec, self.evidence, CORE, calibration)
        self.assertEqual(value.manifest_sha256, identity(self.spec['calibration_manifest']))
        self.assertEqual(record['terminal_pseudo_rows_removed'], 24)

    def test_main_persists_failure_and_returns_one_before_importing_models(self):
        self.spec['limits']['controls'] = 289
        path = self.root / 'spec.json'
        path.write_text(json.dumps(self.spec))
        self.assertEqual(worker.main([str(path), str(self.evidence)]), 1)
        failure = json.loads((self.evidence / 'WORKER_FAILURE.json').read_bytes())
        self.assertEqual(failure['error_type'], 'ValueError')
        self.assertFalse(failure['automatic_replay'])


if __name__ == '__main__':
    unittest.main()

