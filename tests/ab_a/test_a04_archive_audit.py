"""Journal checks enforce the recorded intervention and common reference clock."""
from copy import deepcopy
import unittest
from research.ab_a.a04_archive_audit import check_branch


class PairJournalTests(unittest.TestCase):
    def setUp(self):
        old=dict(plan_id='old',queried_at=6,available_at=6,source_id='fte6101',actions=[[.1,0.]]*6)
        new=dict(plan_id='reference8',queried_at=8,available_at=8,source_id='fte6101',
                 actions=[[.2,0.],[1.,0.]]+[[.2,0.]]*4)
        branch=dict(status='VALID_POLICY_FAILURE',reason='SELECTED_ACTION_OUTSIDE_ENVELOPE',completed_controls=2,full_success=False)
        self.row=dict(slot=dict(control=7,source_id='fte6101'),cut_identity={'id':'fixed'},branches={'continue':branch})
        self.meta=dict(queue=dict(old=old,new=new))
        self.records=[dict(kind='restore',cut_identity=self.row['cut_identity'],intervention='continue'),
            dict(kind='control',control=7,plan_id='old',lane=1,action=[.1,0.],terminated=False,
                 truth_before=dict(control=7,time=.7),truth_after=dict(control=8,time=.8)),
            dict(kind='query',plan=new),
            dict(kind='control',control=8,plan_id='reference8',lane=0,action=[.2,0.],terminated=False,
                 truth_before=dict(control=8,time=.8),truth_after=dict(control=9,time=.9)),
            dict(kind='invalid_action',control=9,plan_id='reference8',lane=1,action=[1.,0.]),
            dict(kind='terminal',status=branch['status'],reason=branch['reason'],completed_controls=2)]

    def test_envelope_failure_is_valid_without_fabricating_an_extra_native_control(self):
        value=check_branch(self.records,self.row,'continue',self.meta)
        self.assertEqual(value['controls'],2)
        self.assertEqual(value['query_controls'],[8])
        self.assertEqual(value['invalid_action']['control'],9)

    def test_missing_reference_query_and_wrong_first_lane_are_rejected(self):
        missing=deepcopy(self.records);missing.pop(2)
        with self.assertRaisesRegex(ValueError,'query missing'):
            check_branch(missing,self.row,'continue',self.meta)
        wrong=deepcopy(self.records);wrong[1]['action']=[.11,0.]
        with self.assertRaisesRegex(ValueError,'time-aligned'):
            check_branch(wrong,self.row,'continue',self.meta)


if __name__ == '__main__':
    unittest.main()
