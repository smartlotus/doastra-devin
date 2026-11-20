"""Synthetic offline semantic checks, never a real B1 source qualification."""
from copy import deepcopy
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
import torch
from . import adapter as a

REPORT = a.ROOT / 'reports/b1_second_task_20261028/smol_adapter041'


def fixture(root):
    actions = np.array([[1., -.5, .25, 1.], [-.25, 1., -.5, -1.], [.5, .25, 1., .5]], dtype=np.float32)
    joints = np.arange(24, dtype=np.float32).reshape(4, 6) / 20
    images = np.empty((4, 128, 128, 3), dtype=np.uint8)
    images[:] = [11, 71, 231]
    arrays = {'observation.state': joints, 'action': actions,
              a.IMAGE_KEYS[0]: images, a.IMAGE_KEYS[1]: images[:, :, ::-1].copy()}
    # Shared immutable feature files are intentional: the fixture tests the
    # reader/semantics, not scientific independence of synthetic episodes.
    refs = {}
    for key, value in arrays.items():
        path = root / (key + '.npy')
        np.save(path, value, allow_pickle=False)
        refs[key] = dict(path=path.name, sha256=a.identity.sha(path))
    rows = [dict(id=f'fixture{i}', seed=1000+i, group=f'group{i}', frames=3,
                 partition='train' if i < 30 else 'validation', status='COLLECTED',
                 initial_goal=[.26, -.0375, .0005], files=deepcopy(refs),
                 trace_sha256=str(i % 10)*64, source_manifest_sha256='a'*64) for i in range(31)]
    ids = [r['id'] for r in rows[:30]]
    stats = {}
    for key in ('observation.state', 'action'):
        x = np.concatenate([arrays[key][:3]] * 30).astype(np.float64)
        stats[key] = dict(mean=x.mean(0).tolist(), std=np.maximum(x.std(0), 1e-3).tolist())
    m = dict(schema=a.b1.SCHEMA, line_id='branch1_cubeplace', source='simulation_expert',
             source_profile='FRESH_SAME_CLOUD120_MAX133', parent_bundle_sha256='b'*64,
             recipe=deepcopy(a.b1.RECIPE), task_contract=dict(spec=dict(task='cube_place', image_size=128,
                 max_delta=.008, control_hz=10, place_tolerance=.018)),
             episodes=rows, stats=stats,
             data=dict(base30_ids=ids, expanded_ids=ids, validation_ids=['fixture30'], fit_ids=ids,
                 reserved_test_metadata=[dict(id='sealed', root=9999, group='sealed')],
                 stats_sha256=a.identity.digest(stats),
                 pending=[dict(status='NOT_COLLECTED', root=None, episode_id=None) for _ in range(90)]))
    m['contract_id'] = a.b1.contract_hash(m)
    return m, arrays


class SemanticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        REPORT.mkdir(parents=True, exist_ok=True)
        cls.temp = tempfile.TemporaryDirectory(prefix='fixture_', dir=REPORT)
        cls.root = Path(cls.temp.name)
        cls.manifest, cls.raw = fixture(cls.root)
        cls.bound = cls.bind(cls.manifest)

    @classmethod
    def tearDownClass(cls):
        cls.bound.close()
        cls.temp.cleanup()

    @classmethod
    def bind(cls, manifest, **kwargs):
        return a.BoundDataset(cls.root, manifest, expected_contract_id=manifest['contract_id'],
                              expected_parent_sha256='b'*64, **kwargs)

    def test_action_inverse_sign_scale_and_gripper(self):
        batch = self.bound.batch([(0, 0)])
        command = a.decode_actions(batch['action'], self.manifest['stats'])[0]
        np.testing.assert_allclose(command[:3], self.raw['action'], atol=1e-7)
        # Positive X, negative Y, positive Z: exact 8, -4, 2 millimetres.
        np.testing.assert_allclose(command[0, :3] * .008, [.008, -.004, .002], atol=1e-9)
        np.testing.assert_allclose(.4 * (1-command[:2, 3]), [0., .8], atol=1e-7)
        # Extremely large predicted normalized commands must saturate in env units.
        saturated = a.decode_actions(torch.full((1, 16, 32), 1e6), self.manifest['stats'])
        self.assertTrue(torch.equal(saturated, torch.ones(1, 16, 4)))

    def test_existing_base30_stats_roundtrip_without_raw_qualification(self):
        path = a.ROOT / '.runtime/b1_remaining_20261024/integration003/package/evidence/STATS.json'
        self.assertEqual(a.identity.sha(path), '85bf3f6bf5cbfe87bfb42c9ba27928297961d669e8d2a59729462b6b47516f0b')
        stats = json.loads(path.read_text(encoding='utf8'))
        command = torch.tensor([.25, -.5, .75, -1.]).expand(1,16,4)
        normalized = (command-torch.tensor(stats['action']['mean']))/torch.tensor(stats['action']['std'])
        restored = a.decode_actions(normalized, stats)
        torch.testing.assert_close(restored, command)
        np.testing.assert_allclose(restored[0,0,:3]*.008, [.002,-.004,.006], atol=1e-9)

    def test_state_goal_units_camera_and_serving_parity(self):
        batch = self.bound.batch([(0, 1)])
        memory = a.ControlMemory('executed_target_v1')
        memory.commit(self.raw['action'][0])
        served = a.observation(self.raw['observation.state'][1], [.26, -.0375],
            {k:self.raw[k][1] for k in a.IMAGE_KEYS}, memory, self.manifest['stats'])
        torch.testing.assert_close(batch['observation.state'], served['observation.state'])
        self.assertEqual(batch['observation.state'].dtype, torch.float32)
        self.assertEqual(served['observation.state'].dtype, torch.float32)
        # Float32 subtraction of decimal metre offsets loses a few ULPs.
        np.testing.assert_allclose(batch['observation.state'][0, 6:8], [.5, -.5], rtol=0, atol=3e-7)
        for key in a.IMAGE_KEYS:
            self.assertEqual(batch[key].dtype, torch.float32)
            self.assertEqual(served[key].dtype, torch.float32)
            torch.testing.assert_close(batch[key], served[key])
            np.testing.assert_allclose(batch[key][0, :, 0, 0], np.array([11, 71, 231])/255, atol=1e-7)
        self.assertEqual(served['task'], [a.TASK])

    def test_strict_past_memory_and_reset(self):
        from research.b1_formal30_20261024.cubeplace_unit.control_memory import causal_channels
        source = self.raw['action']
        past = causal_channels(source)
        altered = source.copy(); altered[1:] *= -1
        np.testing.assert_array_equal(past[:2], causal_channels(altered)[:2])
        np.testing.assert_array_equal(past[0], [0,0,0])
        np.testing.assert_allclose(past[1], [.08,-.04,.02], atol=1e-8)
        memory = a.ControlMemory('executed_target_v1')
        for i, action in enumerate(source):
            np.testing.assert_allclose(memory.channel(), past[i], atol=1e-8)
            # Merely decoding a predicted plan must not alter accepted memory.
            a.decode_actions(self.bound.batch([(0, i)])['action'], self.manifest['stats'])
            np.testing.assert_allclose(memory.channel(), past[i], atol=1e-8)
            memory.commit(action)
        np.testing.assert_allclose(memory.channel(), past[-1], atol=1e-8)
        memory.reset(); np.testing.assert_array_equal(memory.channel(), [0,0,0])

    def test_tail_and_dimension_masks_preserve_gradients(self):
        batch = self.bound.batch([(0, 2), (0, 0)])
        packed = a.padded_inputs(batch)
        self.assertEqual(packed['state_valid_mask'].sum().item(), 11)
        self.assertEqual(packed['action_valid_mask'].sum().item(), 16)  # (1+3)*4
        self.assertTrue(torch.equal(packed['action'][..., 4:], torch.zeros(2,16,28)))
        losses = torch.full((2,16,32), float('nan'))
        losses[0,0,:4] = torch.tensor([1.,4.,9.,16.])
        losses[1,:3,:4] = 2.
        losses.requires_grad_()
        result = a.task_loss(losses, batch['action_is_pad'])
        torch.testing.assert_close(result, torch.tensor([7.5, 2.]))
        result.sum().backward()
        self.assertTrue(torch.equal(losses.grad[~packed['action_valid_mask']], torch.zeros(1008)))
        torch.testing.assert_close(losses.grad[0,0,:4], torch.full((4,), .25))
        with self.assertRaises(ValueError):
            a.task_loss(losses, torch.ones(2,16,dtype=torch.bool))

    def test_binding_rejects_wrong_parent_split_roots_and_stats(self):
        with self.assertRaisesRegex(ValueError, 'parent'):
            a.BoundDataset(self.root, self.manifest, expected_contract_id=self.manifest['contract_id'],
                           expected_parent_sha256='c'*64)
        for change in ('root', 'split', 'stats', 'truth', 'provenance'):
            m = deepcopy(self.manifest)
            if change == 'root': m['episodes'][-1]['seed'] = m['episodes'][0]['seed']
            if change == 'split': m['data']['validation_ids'] = [m['data']['base30_ids'][0]]
            if change == 'stats':
                m['stats']['action']['mean'][0] += .1
                m['data']['stats_sha256'] = a.identity.digest(m['stats'])
            if change == 'truth': m['episodes'][0]['files']['object_pose'] = m['episodes'][0]['files']['action']
            if change == 'provenance': m['episodes'][0]['trace_sha256'] = 'not-a-sha'
            m['contract_id'] = a.b1.contract_hash(m)
            with self.subTest(change=change), self.assertRaises(ValueError): self.bind(m)
        with self.assertRaises(ValueError): self.bind(self.manifest, partition='test')
        with self.assertRaises(ValueError): self.bind(self.manifest, dose=120)

    def test_raw_changed_and_n_plus_one_rejected(self):
        m = deepcopy(self.manifest)
        path = self.root / 'invalid_state.npy'
        np.save(path, self.raw['observation.state'][:-1], allow_pickle=False)
        m['episodes'][0]['files']['observation.state'] = dict(path=path.name, sha256=a.identity.sha(path))
        m['contract_id'] = a.b1.contract_hash(m)
        with self.assertRaisesRegex(ValueError, 'N/N'):
            self.bind(m)
        path = self.root / 'action.npy'
        original = path.read_bytes()
        try:
            with path.open('r+b') as stream:
                stream.seek(-1, 2); stream.write(bytes([original[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, 'changed since admission'):
                self.bound.batch([(0,0)])
        finally:
            with path.open('r+b') as stream:
                stream.seek(-1, 2); stream.write(original[-1:])

    def test_illegal_model_inputs_and_anchor_rejected(self):
        valid = self.bound.batch([(0,0)])
        for key, value in [('task', 'pushT'), ('observation.language.tokens', torch.ones(1)),
                           ('object_pose', torch.ones(7)), ('observation.state', torch.ones(1,5))]:
            with self.subTest(key=key), self.assertRaises(ValueError): a.canonical_batch({**valid, key:value})
        for indices in [[(-1,0)], [(0,3)], [(0,-1)], []]:
            with self.assertRaises(ValueError): self.bound.batch(indices)
        x = valid['action'].clone(); x[0,0,0] = float('nan')
        with self.assertRaises(ValueError): a.decode_actions(x, self.manifest['stats'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
