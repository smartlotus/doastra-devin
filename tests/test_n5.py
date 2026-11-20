import copy
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import n5_pipeline as n5


def base_config():
    return n5.validate(n5.read_json(n5.CONFIG))


class N5ConfigTests(unittest.TestCase):
    def test_registered_config_passes(self):
        c = base_config()
        self.assertEqual(c['arms'], [2, 4, 8, 24])
        self.assertEqual(c['eval_workers'], 2)

    def test_dose_ladder_is_pinned(self):
        c = base_config(); c['arms'] = [2, 4, 8]
        with self.assertRaises(ValueError): n5.validate(c)

    def test_eval_workers_capped_at_two(self):
        c = base_config(); c['eval_workers'] = 3
        with self.assertRaises(ValueError): n5.validate(c)
        c = base_config(); c['eval_workers'] = 0
        with self.assertRaises(ValueError): n5.validate(c)

    def test_gpu_and_downstream_constraints(self):
        for k, v in [('gpu_workers', 2), ('mode', 'act_a2'), ('auto_n6', True),
                     ('total_active_hours', 9), ('max_steps', 1001),
                     ('train_hours', 4), ('eval_hours', 1.5)]:
            c = base_config(); c[k] = v
            with self.assertRaises(ValueError): n5.validate(c)

    def test_rehearsal_relaxes_ladder_and_seeds(self):
        c = base_config()
        c.update(rehearsal=True, arms=[2, 4], train_seeds=[3199], updates=2,
                 eval_count=1, eval_seed_base=99310, max_steps=3, checkpoint_every=2)
        self.assertTrue(n5.validate(c))


class N5PlanTests(unittest.TestCase):
    def test_node_count_and_deps(self):
        c = base_config()
        nodes = n5.plan(c)
        self.assertEqual(len(nodes), 1 + 8 * 4)
        by_id = {n['id']: n for n in nodes}
        for n in nodes:
            if n['kind'] == 'fit':
                self.assertEqual(n['deps'], [f"train_d{n['id'].split('_')[1][1:]}_{n['seed']}"])
            if n['kind'] == 'eval':
                tag = n['id'].split('_')[1]
                self.assertEqual(n['deps'], [f"fit_{tag}_{n['seed']}"])
        self.assertEqual(sum(n['kind'] == 'eval' for n in nodes) * c['eval_count'], 640)

    def test_arm_ids_nested_prefixes(self):
        c = base_config()
        b = {'train_ids': ['h%02d' % i for i in range(24)] + ['t1'],
             'catalog': {**{('h%02d' % i): {'cell': 'home'} for i in range(24)},
                         't1': {'cell': 'target_x_p020'}}}
        arms = n5.arm_ids(c, b)
        self.assertEqual(list(arms), [2, 4, 8, 24])
        self.assertEqual(arms[2], ['h00', 'h01'])
        self.assertEqual(len(arms[24]), 24)
        self.assertTrue(set(arms[2]) < set(arms[4]) < set(arms[8]) < set(arms[24]))

    def test_arm_members_tolerates_string_keys(self):
        m = {'arms': {'2': ['a', 'b'], '24': ['a']}}
        self.assertEqual(n5.arm_members(m, 2), ['a', 'b'])
        self.assertEqual(n5.arm_members(m, '24'), ['a'])


class N5SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.plan = n5.plan(base_config())
        self.by = {n['id']: n for n in self.plan}

    def test_audit_first_and_gpu_serial(self):
        out = n5.next_launches(set(), None, [], self.plan, 2)
        self.assertEqual([n['id'] for n in out], ['audit'])

    def test_train_blocks_fit_and_evals(self):
        out = n5.next_launches({'audit'}, None, [], self.plan, 2)
        self.assertEqual([n['id'] for n in out], ['train_d2_3101', 'train_d2_3102'][:1])
        # one GPU slot only: train_d2_3101 starts, train_d2_3102 must wait
        running = [self.by['train_d2_3101']]
        out = n5.next_launches({'audit'}, None, running, self.plan, 2)
        self.assertEqual(out, [])

    def test_two_evals_run_in_parallel_after_fit(self):
        done = {'audit', 'train_d2_3101', 'fit_d2_3101'}
        running = [self.by['train_d2_3102']]
        out = n5.next_launches(done, None, running, self.plan, 2)
        self.assertEqual([n['id'] for n in out],
                         ['eval_d2_3101_initial', 'eval_d2_3101_final'])

    def test_eval_slots_respected(self):
        done = {'audit', 'train_d2_3101', 'fit_d2_3101'}
        running = [self.by['eval_d2_3101_initial'], self.by['eval_d2_3101_final']]
        out = n5.next_launches(done, None, running, self.plan, 2)
        # eval slots are full but the GPU slot is free: next train pipelines in
        self.assertEqual([n['id'] for n in out], ['train_d2_3102'])
        # three evals cannot run even when the GPU slot is free; the GPU
        # slot pipelines the next arm's training instead
        done.add('train_d2_3102'); done.add('fit_d2_3102')
        out = n5.next_launches(done, None, running, self.plan, 2)
        self.assertEqual([n['id'] for n in out], ['train_d4_3101'])

    def test_one_worker_degrades_to_serial(self):
        done = {'audit', 'train_d2_3101', 'fit_d2_3101'}
        running = [self.by['eval_d2_3101_initial']]
        out = n5.next_launches(done, None, running, self.plan, 1)
        # single eval slot busy; GPU slot pipelines the next train in
        self.assertEqual([n['id'] for n in out], ['train_d2_3102'])
        out = n5.next_launches(done, None, running + [self.by['train_d2_3102']],
                               self.plan, 1)
        self.assertEqual(out, [])

    def test_no_launch_after_failure(self):
        out = n5.next_launches(set(), ('train_d2_3101', 'exit 1'), [], self.plan, 2)
        self.assertEqual(out, [])

    def test_deduplicated_launch(self):
        running = [self.by['audit']]
        out = n5.next_launches(set(), None, running, self.plan, 2)
        self.assertEqual(out, [])


class N5BudgetTests(unittest.TestCase):
    def test_budget_does_not_reset(self):
        s = {'used_seconds': 28800., 'active_since': 100.}
        n5.reconcile_budget(s, 120.)
        n5.reconcile_budget(s, 200.)
        self.assertEqual(s['used_seconds'], 28820.)

    def test_child_creation_time_multi(self):
        import psutil
        created = psutil.Process().create_time()
        alive = {'children': [{'pid': os.getpid(), 'created': created}]}
        dead = {'children': [{'pid': os.getpid(), 'created': created - 60}]}
        self.assertTrue(n5.child_alive(alive))
        self.assertFalse(n5.child_alive(dead))
        self.assertFalse(n5.child_alive({'children': []}))
        self.assertTrue(n5.child_alive({'child': {'pid': os.getpid(), 'created': created}}))


if __name__ == '__main__':
    unittest.main()
