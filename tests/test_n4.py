import copy
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import n4_pipeline as n4


class N4Tests(unittest.TestCase):
    def test_plan_counts_and_cohort_indices(self):
        c = n4.validate(n4.read_json(n4.CONFIG))
        nodes = n4.plan(c)
        self.assertEqual(len(nodes), 25)
        self.assertEqual(sum(n['kind']=='eval' for n in nodes)*c['eval_count'], 480)
        self.assertTrue(all(type(n['cohort']) is int for n in nodes if n['kind']=='train'))

    def test_cohorts_are_exact_disjoint_sorted_pairs(self):
        c = n4.read_json(n4.CONFIG)
        b = {'train_ids':list('fedcba'), 'catalog':{i:{'cell':'home'} for i in 'abcdef'}}
        self.assertEqual(n4.cohort_ids(c,b), [['a','b'],['c','d'],['e','f']])
        changed=copy.deepcopy(c);changed['cohorts'][1]=[0,3]
        with self.assertRaises(ValueError):n4.validate(changed)

    def test_budget_does_not_reset(self):
        s={'used_seconds':28800.,'active_since':100.}
        n4.reconcile_budget(s,120.)
        n4.reconcile_budget(s,200.)
        self.assertEqual(s['used_seconds'],28820.)

    def test_child_creation_time(self):
        import psutil
        created=psutil.Process().create_time()
        self.assertTrue(n4.child_alive({'child':{'pid':os.getpid(),'created':created}}))
        self.assertFalse(n4.child_alive({'child':{'pid':os.getpid(),'created':created-60}}))

    def test_gpu_parallel_and_unbounded_stage_rejected(self):
        for k,v in [('gpu_workers',2),('max_steps',1001),('train_hours',3),('auto_n5',True)]:
            c=n4.read_json(n4.CONFIG);c[k]=v
            with self.assertRaises(ValueError):n4.validate(c)
