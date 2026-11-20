import copy
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import n6_pipeline as n6
import n6_data as nd
import n6_diffusion as dfx


def base_config():
    return n6.validate(n6.read_json(n6.CONFIG))


class N6ConfigTests(unittest.TestCase):
    def test_registered_config_passes(self):
        c = base_config()
        self.assertEqual([g['group'] for g in c['groups']], ['a', 'b'])
        self.assertEqual(c['groups'][0]['arms'], ['tgt5s', 'tgt5f', 'cov13'])
        self.assertEqual(c['groups'][1]['arms'], ['d8', 'd24'])
        self.assertEqual(c['eval_workers'], 2)

    def test_group_shape_is_pinned(self):
        for mutate in (lambda c: c['groups'][0]['arms'].append('cov99'),
                       lambda c: c['groups'][1].update(arms=['d8']),
                       lambda c: c['groups'].pop(),
                       lambda c: c['groups'][1].update(doses=[8, 16])):
            c = base_config(); mutate(c)
            with self.assertRaises(ValueError): n6.validate(c)

    def test_downstream_and_budget_limits(self):
        for k, v in [('auto_n7', True), ('gpu_workers', 2), ('eval_workers', 3),
                     ('total_active_hours', 9), ('max_steps', 1001), ('train_hours', 4),
                     ('checkpoint_every', 0), ('eval_count_b', 41), ('eval_count_a', 17)]:
            c = base_config(); c[k] = v
            with self.assertRaises(ValueError): n6.validate(c)

    def test_rehearsal_relaxes(self):
        c = base_config()
        c.update(rehearsal=True, updates=2, eval_count_a=1, eval_count_b=1,
                 eval_seed_base_a=99410, eval_seed_base_b=99510, max_steps=3, checkpoint_every=2,
                 groups=[{'group': 'a', 'arms': ['tgt5s'], 'seeds': [4199]},
                         {'group': 'b', 'arms': ['d8'], 'seeds': [4299], 'doses': [8]}])
        self.assertTrue(n6.validate(c))


class N6PlanTests(unittest.TestCase):
    def test_node_count_and_dependencies(self):
        c = base_config()
        nodes = n6.plan(c)
        self.assertEqual(len(nodes), 41)
        kinds = {k: sum(1 for n in nodes if n['kind'] == k) for k in ('cpu', 'train', 'fit', 'eval')}
        self.assertEqual(kinds, {'cpu': 1, 'train': 10, 'fit': 10, 'eval': 20})
        train_ids = {n['id'] for n in nodes if n['kind'] == 'train'}
        for n in nodes:
            if n['kind'] == 'fit':
                self.assertIn(n['deps'][0], train_ids)
            if n['kind'] == 'eval':
                self.assertEqual(n['deps'], [f"fit_{n['group']}_{n['arm']}_{n['seed']}"])
        self.assertEqual(sum(1 for n in nodes if n['kind'] == 'eval' and n['group'] == 'a'), 12)
        self.assertEqual(sum(1 for n in nodes if n['kind'] == 'eval' and n['group'] == 'b'), 8)

    def test_checkpoint_role_mapping(self):
        c = base_config()
        node = {'group': 'b', 'arm': 'd8', 'seed': 4201, 'role': 'initial'}
        p = n6.checkpoint(Path('r'), node, c)
        self.assertEqual(p.parts[-3:], ('train_b_d8_4201', 'checkpoints', 'step_000000'))
        node['role'] = 'final'
        p = n6.checkpoint(Path('r'), node, c)
        self.assertEqual(p.parts[-1], f'step_{c["updates"]:06d}')

    def test_n5_prefix_rule(self):
        bundle = {'train_ids': ['h2', 'h1', 't1', 'h3'], 'catalog': {
            'h2': {'cell': 'home'}, 'h1': {'cell': 'home'}, 'h3': {'cell': 'home'},
            't1': {'cell': 'target_x_p020'}}}
        self.assertEqual(n6.n5_prefix_ids(bundle, 2), ['h1', 'h2'])
        with self.assertRaises(ValueError): n6.n5_prefix_ids(bundle, 4)

    def test_arm_ids_uses_bundle_and_prefixes(self):
        c = base_config()
        homes = [f'h{i:02d}' for i in range(24)]
        prefix_bundle = {'train_ids': homes, 'catalog': {h: {'cell': 'home'} for h in homes}}
        bundles = {'tgt5s': {'train_ids': ['a', 'b'], 'catalog': {}},
                   'tgt5f': {'train_ids': ['a'], 'catalog': {}},
                   'cov13': {'train_ids': ['a', 'b', 'c'], 'catalog': {}},
                   n6.N5_BUNDLE: prefix_bundle}
        ids = n6.arm_ids(c, bundles)
        self.assertEqual(ids['a_cov13'], ['a', 'b', 'c'])
        self.assertEqual(ids['b_d8'], homes[:8])
        self.assertEqual(ids['b_d24'], homes[:24])
        self.assertIn('a_tgt5s', ids)

    def test_eval_conditions(self):
        c = base_config()
        a = n6.eval_conditions(c, 'a')
        self.assertEqual([x['id'] for x in a], list(n6.EVAL_CELLS_A))
        kinds = {x['kind'] for x in a}
        self.assertEqual(kinds, {'home', 'target', 'object', 'joint'})
        self.assertEqual([x['id'] for x in n6.eval_conditions(c, 'b')], ['home'])


class N6SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.plan = n6.plan(base_config())
        self.by = {n['id']: n for n in self.plan}

    def test_audit_then_single_gpu(self):
        self.assertEqual([n['id'] for n in n6.next_launches(set(), None, [], self.plan, 2)], ['audit'])
        done = {'audit'}
        first = n6.next_launches(done, None, [], self.plan, 2)
        self.assertEqual(len(first), 1)
        running = [first[0]]
        self.assertEqual(n6.next_launches(done, None, running, self.plan, 2), [])

    def test_eval_slots_parallel_after_fit(self):
        done = {'audit', 'train_a_tgt5s_4101', 'fit_a_tgt5s_4101'}
        out = n6.next_launches(done, None, [], self.plan, 2)
        ids = [n['id'] for n in out]
        self.assertIn('eval_a_tgt5s_4101_initial', ids)
        self.assertIn('eval_a_tgt5s_4101_final', ids)
        # the GPU slot also pipelines the next training
        self.assertTrue(any(n['kind'] == 'train' for n in out))

    def test_no_launch_after_failure(self):
        self.assertEqual(n6.next_launches(set(), ('x', 'exit 1'), [], self.plan, 2), [])


class N6DataTests(unittest.TestCase):
    def test_arm_definitions(self):
        self.assertEqual(len(nd.CELLS5), 5)
        self.assertEqual(len(nd.CELLS13), 13)
        self.assertTrue(set(nd.CELLS5) <= set(nd.CELLS13))
        self.assertEqual(sorted(nd.ARMS), ['cov13', 'tgt5f', 'tgt5s'])
        self.assertEqual(nd.ARMS['cov13'], (nd.CELLS13, 4))
        self.assertIsNone(nd.ARMS['tgt5f'][1])

    def test_selection_is_outcome_blind_and_deterministic(self):
        episodes = [
            {'id': 'h3', 'split': 'train', 'cell': 'home', 'seed': 3, 'frames': 10},
            {'id': 'h1', 'split': 'train', 'cell': 'home', 'seed': 1, 'frames': 10},
            {'id': 'h2', 'split': 'train', 'cell': 'home', 'seed': 2, 'frames': 10},
            {'id': 'v1', 'split': 'validation', 'cell': 'home', 'seed': 9, 'frames': 10},
            {'id': 'c1', 'split': 'train', 'cell': 'target_x_m020', 'seed': 21, 'frames': 10},
            {'id': 'c2', 'split': 'train', 'cell': 'target_x_m020', 'seed': 22, 'frames': 10},
            {'id': 'd1', 'split': 'train', 'cell': 'target_x_p020', 'seed': 23, 'frames': 10},
            {'id': 'e1', 'split': 'train', 'cell': 'target_y_m020', 'seed': 24, 'frames': 10},
            {'id': 'f1', 'split': 'train', 'cell': 'target_y_p020', 'seed': 25, 'frames': 10},
        ]
        train, valid = nd.arm_selection({'episodes': episodes}, 'tgt5s')
        home = [r['id'] for r in train if r['cell'] == 'home']
        self.assertEqual(home, ['h1', 'h2', 'h3'])
        self.assertEqual([r['id'] for r in valid], ['v1'])
        self.assertEqual(len({r['cell'] for r in train}), 5)
        train2, _ = nd.arm_selection({'episodes': episodes}, 'tgt5s')
        self.assertEqual([r['id'] for r in train2], [r['id'] for r in train])


class N6DiffusionTests(unittest.TestCase):
    def test_spec_and_layout_pin(self):
        spec = dfx.diffusion_spec()
        self.assertEqual(set(spec), set(dfx.SPEC_KEYS))
        self.assertEqual(dfx.HORIZON, 16)
        self.assertEqual(dfx.N_OBS, 2)
        dfx.validate_diffusion_spec(spec)
        bad = copy.deepcopy(spec); bad['microbatch'] = 99
        with self.assertRaises(ValueError): dfx.validate_diffusion_spec(bad)

    def test_batch_layout_shapes(self):
        """Batch geometry must match DiffusionPolicy's expected (B, n_obs, ...) layout."""
        import numpy as np
        bundle_path = Path(n6.N6_PREPARE) / 'bundle_tgt5s.json'
        if not bundle_path.exists():
            self.skipTest('prepared bundle not present')
        import json
        bundle = json.loads(bundle_path.read_text(encoding='utf-8-sig'))
        row = bundle['catalog'][bundle['train_ids'][0]]
        ds = dfx.DiffusionBatchDataset(bundle_path, [row['id']])
        batch = ds.batch([(0, 3)], 'cpu')
        self.assertEqual(tuple(batch['observation.images.cam_top'].shape), (1, dfx.N_OBS, 3, 224, 224))
        self.assertEqual(tuple(batch['observation.images.cam_side'].shape), (1, dfx.N_OBS, 3, 224, 224))
        self.assertEqual(tuple(batch['observation.state'].shape), (1, dfx.N_OBS, 5))
        self.assertEqual(tuple(batch['action'].shape), (1, dfx.HORIZON, 2))
        self.assertEqual(tuple(batch['action_is_pad'].shape), (1, dfx.HORIZON))
        self.assertEqual(batch['action_is_pad'].dtype, __import__('torch').bool)
        self.assertTrue(float(batch['observation.images.cam_top'].max()) <= 1.0)


if __name__ == '__main__':
    unittest.main()
