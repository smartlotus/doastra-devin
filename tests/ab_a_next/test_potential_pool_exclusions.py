"""Actual pinned loop endpoint andwhole potential-pool reservation regressions."""
import ast
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

TASK=Path(__file__).resolve().parents[2];sys.path.insert(0,str(TASK/'research/ab_a_next'))
m=importlib.import_module('potential_pool_exclusions')


class PotentialPoolTests(unittest.TestCase):
    def test_original_pinned_generator_can_attempt_upper_endpoint_before_raising(self):
        body,_=m.pinned(TASK.parents[1],'research/skill_recovery/rollout.py',m.PRODUCERS['research/skill_recovery/rollout.py'])
        fn,=[n for n in ast.parse(body).body if isinstance(n,ast.FunctionDef) and n.name=='materialize_dev_resets']
        # Only remove import statements fromthis isolated fake-backend test.
        # Native calls/common module imports are never executed;loop body stays.
        fn.body=[n for n in fn.body if not isinstance(n,(ast.Import,ast.ImportFrom))]
        scope=dict(np=np,DEV_RESET_BASE=20261301,FINAL_EVAL_RESET_BASE=20261201)
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'original_pinned_loop_fixture','exec'),scope)
        calls=[];backend=NS(ee=1,env=NS(model=NS(body=lambda _:NS(id=0)),data=NS(ncon=0)),
            reset=lambda condition,seed:calls.append(seed),truth=lambda _:dict(dxy=0.,yaw_error_deg=0.))
        with self.assertRaises(RuntimeError):scope['materialize_dev_resets'](backend,count=1,base_seed=100,max_probe=2)
        self.assertEqual(calls,[100,101,102])
    def test_actual_frozen_pools_reserve_all13missing_intervals_without_reopening(self):
        r=m.collect(TASK);ranges=r['candidate_blocked_seed_ranges']
        def covered(seed):return any(lo<=seed<=hi for lo,hi in ranges)
        self.assertEqual(len(r['potential_pools']),13)
        for seed in (20261501,20262401,20263401,20272501,20273501,20274501,20275001,20275501,20287901,20292004,20292100,20300100,20301001,20301200):self.assertTrue(covered(seed),seed)
        self.assertFalse(covered(887721),'CubePlace span mustnot be promoted to PushT')
        self.assertTrue(all(not row['actual_exposure_count_inferred'] for row in r['potential_pools']))
        self.assertEqual(len(r['preserved_UNKNOWN_ids']),2);self.assertEqual(r['B_reserved_seeds'],list(range(955113001,955113007)))
        self.assertFalse(r['inputs_pinned']);self.assertFalse(r['old_runs_reopened']);self.assertFalse(r['outcome_selection'])


if __name__=='__main__':unittest.main()
