"""Admission keeps the frozen unit and never rescues tied or unknown labels."""

import json
import math
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/ab_a_next'))
from scoped_pilot_analysis import gate,pose_endpoints


class FrozenLearningGateTests(unittest.TestCase):
    def setUp(self):
        self.plan=json.loads((ROOT/'plans/20261112_ab_a_next/A2_SCOPED_PILOT_PROTOCOL_001.json').read_bytes())
        self.cuts=[dict(root_id=r['root_id'],head=h,status='ELIGIBLE') for r in self.plan['roots'] for h in (6101,6102)]

    def branches(self,opposite=False,tied=False):
        rows=[]
        for r in self.plan['roots']:
            for h in (6101,6102):
                sign=(h==6101) if opposite else (r['order']%2==0)
                for arm in self.plan['arms']:
                    success=True if tied else sign if arm=='COMPLETE_NEW_PREFIX' else not sign
                    rows.append(dict(root_id=r['root_id'],head=h,arm=arm,status='SUCCESS' if success else 'TIMEOUT'))
        return rows

    def test_ties_and_opposite_head_cancellation_close_learning(self):
        for rows in (self.branches(tied=True),self.branches(opposite=True)):
            result=gate(self.plan,self.cuts,rows)
            self.assertEqual(result['status'],'CURRENT_FULL_PREFIX_LEARNING_VERSION_CLOSED')
            self.assertEqual(result['eligible_primary_roots'],24)
            self.assertEqual(result['root_label_counts'],{'tie':24})

    def test_unknown_is_not_a_negative_training_label(self):
        rows=self.branches();target=next(r for r in self.plan['roots'] if r['primary_eligible'])
        one=next(r for r in rows if r['root_id']==target['root_id'] and r['arm']=='COMPLETE_NEW_PREFIX')
        one['status']='UNKNOWN'
        result=gate(self.plan,self.cuts,rows)
        self.assertIn('all_primary_branch_statuses_identified',result['failed_conditions'])
        label=next(r for r in result['root_labels'] if r['root_id']==target['root_id'])
        self.assertIsNone(label['primary_label'])

    def test_split_support_cannot_be_replaced_by_pooled_support(self):
        rows=self.branches();split={r['root_id']:r['split'] for r in self.plan['roots']}
        for row in rows:
            positive=split[row['root_id']]=='fit'
            success=positive if row['arm']=='COMPLETE_NEW_PREFIX' else not positive
            row['status']='SUCCESS' if success else 'TIMEOUT'
        result=gate(self.plan,self.cuts,rows)
        self.assertGreaterEqual(result['root_label_counts']['positive'],2)
        self.assertGreaterEqual(result['root_label_counts']['negative'],2)
        # Strong pooled support cannot supply an absent fit sign.
        self.assertFalse(result['checks']['fit_positive'] and result['checks']['fit_negative'])
        self.assertEqual(result['status'],'CURRENT_FULL_PREFIX_LEARNING_VERSION_CLOSED')

    def test_all_frozen_conditions_can_admit_a_supported_synthetic_dataset(self):
        result=gate(self.plan,self.cuts,self.branches())
        self.assertEqual(result['status'],'A3_PREPARATION_ADMITTED')
        self.assertTrue(all(result['checks'].values()))

    def test_missing_branch_at_one_head_remains_unknown_if_other_parent_succeeded(self):
        rows=self.branches()
        target=next(r['root_id'] for r in self.plan['roots'] if r['primary_eligible'])
        next(r for r in self.cuts if r['root_id']==target and r['head']==6101)['status']='PARENT_SUCCESS'
        rows=[r for r in rows if r['root_id']!=target or r['head']==6102]
        next(r for r in rows if r['root_id']==target and r['arm']=='COMPLETE_NEW_PREFIX')['status']='UNKNOWN'
        result=gate(self.plan,self.cuts,rows)
        self.assertEqual(result['excluded_primary_roots'],1)
        self.assertIn('all_primary_branch_statuses_identified',result['failed_conditions'])


class PoseProjectionTests(unittest.TestCase):
    def test_position_yaw_and_simultaneous_entries_use_the_recorded_control_clock(self):
        def sample(control,position,yaw,terminated=False):
            half=math.radians(yaw)/2
            qpos=[0.]*6+[position,0.,0.01,math.cos(half),0.,0.,math.sin(half)]
            return dict(control=control-1,truth_after=dict(control=control,qpos=qpos),terminated=terminated)
        rows=[sample(26,.3,179),sample(27,.25,180),sample(28,.3,2),sample(29,.25,2)]
        result=pose_endpoints(rows,dict(block_qpos_address=6,target_home_xy_m=[.25,0.],qpos_width=13))
        self.assertEqual(result['first_position_band_control'],27)
        self.assertEqual(result['first_yaw_band_control'],28)
        self.assertEqual(result['first_simultaneous_band_control'],29)
        self.assertEqual(result['native_flag_disagreements'],1)
        self.assertFalse(result['native_success_reclassified'])


if __name__=='__main__':unittest.main()
