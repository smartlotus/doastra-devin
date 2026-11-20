"""Synthetic statistical-contract checks, never empirical scientific evidence."""
import itertools
import unittest

from research.state_robust_visual_control_20261018.analysis import evaluate


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.contract = dict(roots=list(range(20)),seeds=[7101,7102],
            conditions=['home','target_x_m030','target_x_p030','target_y_m030','target_y_p030'],
            statistics=dict(bootstrap_seed=18102061,bootstrap_repeats=1000))
        self.rows = [dict(root=r,seed=s,condition=c,arm=a,success=c=='home' or a=='MASK',
                         valid=True,initial_success=False)
            for r,s,c,a in itertools.product(self.contract['roots'],self.contract['seeds'],
                                          self.contract['conditions'],('FULL','MASK'))]

    def test_complete_reproducible_root_paired_screen(self):
        result = evaluate(self.rows,self.contract)
        self.assertEqual(result,evaluate(list(reversed(self.rows)),self.contract))
        self.assertEqual(result['status'],'PASS')
        self.assertEqual(result['ood_difference_pp'],100.)
        self.assertEqual(result['valid'],400)
        self.assertFalse(result['method_effectiveness_independently_established'])

    def test_missing_or_initially_invalid_not_replaced(self):
        self.assertEqual(evaluate(self.rows[:-1],self.contract)['status'],'INCOMPLETE')
        self.rows[0].update(valid=False,initial_success=True,success=False)
        result = evaluate(self.rows,self.contract)
        self.assertEqual(result['status'],'INCOMPLETE')
        self.assertEqual(result['registered'],400)
        self.assertFalse(result['promotion'])

    def test_duplicate_or_initial_success_inflation_rejected(self):
        with self.assertRaises(ValueError):evaluate(self.rows+[self.rows[0]],self.contract)
        self.rows[0]['initial_success']=True
        with self.assertRaises(ValueError):evaluate(self.rows,self.contract)

    def test_single_seed_gain_is_not_promoted(self):
        for row in self.rows:
            if row['seed']==7102 and row['condition']!='home':row['success']=False
        result=evaluate(self.rows,self.contract)
        self.assertEqual(result['status'],'FAIL')
        self.assertFalse(result['gates']['each_seed_ood_positive'])

    def test_single_spatial_window_gain_is_not_promoted(self):
        for row in self.rows:
            if row['condition'].startswith('target_y_'):row['success']=False
        result=evaluate(self.rows,self.contract)
        self.assertEqual(result['status'],'FAIL')
        self.assertFalse(result['gates']['both_xy_windows_positive'])


if __name__=='__main__':unittest.main(verbosity=2)
