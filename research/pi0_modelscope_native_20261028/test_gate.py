"""Offline stdlib fixtures, not native/GPU acceptance."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


gate = module('amd_native_gate', HERE/'gate.py')
original = module('original_replay', PROJECT/'research/pusht_observation_m2_20261021/gate.py')


def contract():
    return gate.read(PROJECT/'plans/pusht_observation_m2_20261021/OBSERVATION_CONTRACT.json')


def historical():
    return {'python': 'historical fixture', 'versions': dict(gate.VERSIONS), 'mujoco_library_sha256': gate.LIBRARY}


def runtime():
    return dict(platform='linux', python_minor=[3, 12], python='actual runtime fixture',
        versions=dict(gate.VERSIONS), library_sha256=gate.LIBRARY,
        hip='fixture HIP', cuda_build=None, available=True, architecture='gfx fixture',
        mujoco_gl='osmesa', pyopengl_platform='osmesa', torch='fixture torch', device='fixture device')


def binding():
    value = dict(schema=gate.SCHEMA, original_contract_id=gate.CONTRACT,
        historical_metadata_sha256=gate.HISTORICAL, original_contract_sha256=gate.digest(contract()),
        original_python=historical()['python'], runtime=runtime(), sources={'fixture': 'source'},
        preflight='fixture path', preflight_files={'fixture': 'receipt'}, actual_native_calls=0,
        migration='PYTHON_BUILD_ONLY_NATIVE_DISTRIBUTIONS_AND_LIBRARY_UNCHANGED',
        status='AMD_NATIVE_ENVIRONMENT_BOUND_NOT_REPLAYED')
    value['binding_sha256'] = gate.digest(value)
    return value


class Image:
    shape = (224, 224, 3)
    dtype = 'uint8'
    def __init__(self, value=0): self.value = value
    def tobytes(self): return bytes([self.value]) * (224*224*3)


class World:
    def __init__(self, bad_pixels=False): self.step_number=0; self.calls=[]; self.bad_pixels=bad_pixels
    def reset(self, root, delta, kind):
        self.calls.append(('reset', root, tuple(delta), kind)); return 0
    def step(self, live, action, kind):
        self.step_number += 1; self.calls.append(('step', action, kind)); return self.step_number
    def images(self):
        self.calls.append(('images', self.step_number))
        value = int(self.bad_pixels and self.step_number == 1)
        return {'cam_top': Image(value), 'cam_side': Image()}
    live = object()
    class ledger:
        @staticmethod
        def commit(): pass


class GateTests(unittest.TestCase):
    def test_original_contract_identity_caps_and_helper_hashes(self):
        c = contract(); gate.validate_contract(c)
        self.assertEqual(original.CAPS, gate.CAPS)
        self.assertEqual(original.API_CAPS, gate.API_CAPS)
        actual = gate.sources()
        self.assertEqual(c['gate_sha256'], actual['research/pusht_observation_m2_20261021/gate.py'])
        self.assertEqual(c['M1_worker_sha256'], actual['scripts/colab_cli_20261020/saved_timing_native.py'])

    def test_changed_contract_cannot_be_reidentified(self):
        c = contract(); c['fixture_root'] += 1
        c['contract_id'] = gate.digest({k: v for k, v in c.items() if k != 'contract_id'})
        with self.assertRaises(ValueError): gate.validate_contract(c)

    def test_only_python_runtime_migration(self):
        gate.validate_runtime(runtime(), historical())
        for key, bad in [('python_minor', [3, 13]), ('hip', None), ('cuda_build', '12.8'),
                         ('available', False), ('architecture', None), ('mujoco_gl', 'egl'),
                         ('library_sha256', '0'*64), ('versions', dict(gate.VERSIONS, numpy='2.3.0'))]:
            r = runtime(); r[key] = bad
            with self.subTest(key=key), self.assertRaises(ValueError): gate.validate_runtime(r, historical())

    def test_exact_live_binding_required(self):
        b = binding()
        gate.validate_binding(b, contract(), historical(), b['sources'], runtime(), b['preflight_files'])
        for key in ['python', 'torch', 'device', 'architecture']:
            r = runtime(); r[key] += ' changed'
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate.validate_binding(b, contract(), historical(), b['sources'], r, b['preflight_files'])
        with self.assertRaises(ValueError):
            gate.validate_binding(b, contract(), historical(), {'changed': 'source'}, runtime(), b['preflight_files'])
        with self.assertRaises(ValueError):
            gate.validate_binding(b, contract(), historical(), b['sources'], runtime(), {'changed': 'receipt'})

    def test_binding_tamper_or_claim_acceptance_refused(self):
        b = binding(); b['actual_native_calls'] = 49
        with self.assertRaises(ValueError):
            gate.validate_binding(b, contract(), historical(), b['sources'], runtime(), b['preflight_files'])
        b['binding_sha256'] = gate.digest({k: v for k, v in b.items() if k != 'binding_sha256'})
        with self.assertRaises(ValueError):
            gate.validate_binding(b, contract(), historical(), b['sources'], runtime(), b['preflight_files'])

    def test_original_replay_sequence_and_exact_pixels(self):
        initial = {'packet': {'seed': 2036102999, 'delta': [0., 0.]}}
        trace = {'actions': list(range(49)), 'states': list(range(50))}
        frames = {i: {'pixels': {'cam_top': Image(), 'cam_side': Image()}} for i in [0, 1, 49]}
        numeric = lambda reference, actual: {'state': {'passed': reference == actual}}
        world = World()
        result = original.replay_observations(world, initial, trace, frames, numeric)
        self.assertEqual([0, 1, 49], [r['frame'] for r in result])
        self.assertEqual(49, sum(c[0] == 'step' for c in world.calls))
        self.assertEqual([0, 1, 49], [c[1] for c in world.calls if c[0] == 'images'])
        self.assertEqual(('reset', 2036102999, (0., 0.), 'technical_reset'), world.calls[0])
        with self.assertRaisesRegex(ValueError, 'RGB mismatch'):
            original.replay_observations(World(True), initial, trace, frames, numeric)
        with self.assertRaisesRegex(ValueError, 'numeric mismatch'):
            original.replay_observations(World(), initial, trace, frames, lambda *_: {'state': {'passed': False}})

    def test_existing_run_refused_before_runtime_probe(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp, patch.object(gate, 'precompute') as probe:
            with self.assertRaises(ValueError): gate.run(temp, temp, contract(), 1, amd_binding=binding())
            probe.assert_not_called()

    def test_binding_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            path = Path(temp)/'bound.json'; gate.write(path, {'original': True})
            with patch.object(gate, 'observe_runtime') as probe:
                with self.assertRaises(ValueError): gate.bind(temp, contract(), temp, path)
                probe.assert_not_called()
            self.assertEqual({'original': True}, gate.read(path))

    def test_non_linux_refuses_before_torch_import(self):
        with patch.object(sys, 'platform', 'win32'):
            with self.assertRaises(ValueError): gate.observe_runtime()

    def test_preflight_requires_real_success_and_runtime_match(self):
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            root = Path(temp)
            result = {'status': 'SMALL_TENSOR_PASS_NOT_PI0', 'stages': {
                n: {'returncode': 0, 'timeout': False} for n in ['original', 'pip_freeze', 'pip_check', 'hip_tensor']}}
            gate.write(root/'RESULT.json', result)
            r = runtime()
            gate.write(root/'RUN.json', {'python': r['python']})
            gate.write(root/'tensor_result.json', {'torch': r['torch'], 'hip': r['hip'], 'name': r['device'],
                'architecture': r['architecture'], 'bf16_backward': True, 'exact_cpu_reload': True})
            (root/'pip_freeze.stdout').write_text('fixture'); (root/'pip_check.stdout').write_text('fixture')
            self.assertEqual(set(gate.PREFLIGHT_FILES), set(gate.preflight_identity(root, r)))
            bad = copy.deepcopy(r); bad['python'] += ' changed'
            with self.assertRaises(ValueError): gate.preflight_identity(root, bad)

    def test_parent_timer_not_reset(self):
        self.assertEqual((8, 0), original.remaining_outer_timer((10, 0), 2))
        self.assertEqual((.001, 0), original.remaining_outer_timer((1, 0), 2))

    def test_preloaded_shadow_module_refused_by_actual_path_and_hash(self):
        name = 'research.pusht_observation_m2_20261021.gate'
        relative = 'research/pusht_observation_m2_20261021/gate.py'
        b = {'sources': {relative: gate.sha(PROJECT/relative)}}
        accepted = SimpleNamespace(__file__=str(PROJECT/relative))
        with patch.dict(sys.modules, {name: accepted}):
            self.assertIs(accepted, gate.verified_module(name, relative, b))
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                gate.verified_module(name, relative, {'sources': {relative: '0'*64}})
        for shadow in [SimpleNamespace(__file__=str(HERE/'gate.py')), SimpleNamespace()]:
            with patch.dict(sys.modules, {name: shadow}), self.assertRaisesRegex(ValueError, 'path differs'):
                gate.verified_module(name, relative, b)

    def test_integrated_original_scope_and_failed_gate_stops_factories(self):
        calls = []
        world = SimpleNamespace(close=lambda: calls.append('close'))
        server = SimpleNamespace(policy=SimpleNamespace(config=SimpleNamespace(chunk_size=16, n_action_steps=6, num_inference_steps=10)))
        class Ledger:
            def __init__(self, path, caps, deadline): calls.append(('ledger', caps, deadline))
            def persist(self): calls.append('persist')
        def construct(package, backend, ledger): calls.append('world'); return world
        def prefix(output, identity, w, s, **kwargs):
            calls.append(('prefix', kwargs)); return {'status': 'QUALIFICATION_PREFIX_COMPLETE'}
        modules = {
            'research.pi0_min_train_20261021.science_next.native': SimpleNamespace(construct_world=construct),
            'research.pi0_min_train_20261021.science_next.durable': SimpleNamespace(Ledger=Ledger, qualify_prefix=prefix, write=gate.write),
            'research.pi0_min_train_20261021.science_next.adapter': SimpleNamespace()}
        backend = {'action_policy': {'status': 'R0_ACCEPTED_EXPERT_ENVELOPE_DEVELOPMENT_ONLY', 'low': [0, 0], 'high': [1, 1]}}
        with tempfile.TemporaryDirectory(dir=HERE) as temp, patch.object(gate, 'verified_module', side_effect=lambda name, *_: modules[name]), patch.object(gate, 'precompute'), patch.object(gate, 'run', return_value=gate.PASS):
            actual = gate.integrated_qualification(temp, Path(temp)/'ok', contract(), backend, {}, 1000,
                lambda: (calls.append('server') or server), amd_binding=binding())
            self.assertIs(actual[0], world); self.assertIs(actual[1], server)
            self.assertEqual(1, calls.count('world')); self.assertEqual(1, calls.count('server'))
            ledger = next(c for c in calls if isinstance(c, tuple) and c[0] == 'ledger')
            self.assertEqual((24006, 1200300, 48062), tuple(ledger[1][k] for k in ['live_controls', 'live_physics', 'renders']))
            prefix_call = next(c for c in calls if isinstance(c, tuple) and c[0] == 'prefix')
            self.assertEqual(2036305999, prefix_call[1]['root'])
            self.assertEqual(2036305999+1000000+7101, prefix_call[1]['inference_seed'])
        calls.clear()
        with tempfile.TemporaryDirectory(dir=HERE) as temp, patch.object(gate, 'verified_module', side_effect=lambda name, *_: modules[name]), patch.object(gate, 'precompute'), patch.object(gate, 'run', return_value='INCOMPLETE'):
            with self.assertRaises(ValueError):
                gate.integrated_qualification(temp, Path(temp)/'failed', contract(), backend, {}, 1000,
                    lambda: (calls.append('server') or server), amd_binding=binding())
            self.assertEqual([], calls)


if __name__ == '__main__':
    unittest.main()
