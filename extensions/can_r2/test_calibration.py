"""Compare independent command algebra with exact-wheel pure methods only."""
from pathlib import Path
import ast
import copy
import sys
import unittest
from types import SimpleNamespace
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from extensions.can_r2.calibration import conditions,expected,check


class CalibrationTests(unittest.TestCase):
    def test_exact_source_axis_goals_and_clipping(self):
        base=ROOT/'reports/branch3_can_r2_20261020/c1_native_prepare_v1/source_snapshot/robosuite'
        ns={'np':np,'math':__import__('math'),'EPS':np.finfo(np.float64).eps*4}
        selected=[]
        tree=ast.parse((base/'utils/transform_utils.py').read_text())
        for name in ('axisangle2quat','quat2mat'):
            node=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name));node.decorator_list=[];selected.append(node)
        exec(compile(ast.fix_missing_locations(ast.Module(body=selected,type_ignores=[])),'exact_pure_transforms','exec'),ns)
        transform=SimpleNamespace(axisangle2quat=ns['axisangle2quat'],quat2mat=ns['quat2mat'])
        tree=ast.parse((base/'controllers/parts/arm/osc.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='OperationalSpaceController')
        nodes=[copy.deepcopy(n) for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in ('compute_goal_pos','compute_goal_ori')]
        ns['T']=transform;exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),'exact_pure_goal_methods','exec'),ns)
        reference_position=np.array([.2,-.1,.9]);reference_orientation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        for row in conditions():
            a=np.asarray(row['action']);fake=SimpleNamespace(_goal_update_mode='achieved',input_ref_frame='world',goal_pos=None,goal_ori=None,ref_pos=reference_position,ref_ori_mat=reference_orientation,position_limits=None,orientation_limits=None)
            want=expected(a,reference_position,reference_orientation,np.zeros(1))
            self.assertTrue(check(ns['compute_goal_pos'](fake,want['scaled_arm'][:3]),want['position']),row['id'])
            self.assertTrue(check(ns['compute_goal_ori'](fake,want['scaled_arm'][3:]),want['orientation'],'rotation'),row['id'])
            clipped=expected(a*2,reference_position,reference_orientation,np.zeros(1))
            self.assertTrue(np.array_equal(clipped['scaled_arm'],want['scaled_arm']))

    def test_schedule_is_fourteen_unique_registered_conditions(self):
        rows=conditions();self.assertEqual(len(rows),14)
        self.assertEqual(len({tuple(x['action']) for x in rows}),14)
        self.assertTrue(all(np.count_nonzero(x['action'])==1 for x in rows))
        self.assertTrue(all(set(x['action'])<=set((-1.,0.,1.)) for x in rows))

    def test_bound_refuses_wrong_sign_and_nonfinite(self):
        self.assertFalse(check([-.05,0.,0.],[.05,0.,0.]))
        self.assertFalse(check([float('nan')],[0.]))


if __name__=='__main__':unittest.main(verbosity=2)
