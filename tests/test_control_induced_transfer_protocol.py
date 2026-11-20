import unittest
import numpy as np
from research.control_induced_transfer.protocol import first_entry, interpret, budget_geometry


class ProtocolTests(unittest.TestCase):
    def trace(self,n=1001):return np.zeros((n,2)),np.full(n,.02),np.full(n,10.)

    def test_first_boundary_not_retrospective_best_cut(self):
        self.assertEqual(first_entry(*self.trace())['step'],300)

    def test_boundaries_and_success_are_fixed(self):
        b,d,y=self.trace();y[:900]=5
        self.assertEqual(first_entry(b,d,y)['step'],900)
        y[:]=5;self.assertIsNone(first_entry(b,d,y))
        y[:]=10;d[:]=.014;self.assertIsNone(first_entry(b,d,y))
        self.assertEqual(first_entry(b,d,y,purpose='finishing_sentinel')['step'],300)

    def test_small_net_is_not_misreported_as_no_motion(self):
        b,d,y=self.trace();b[289:300,0]=.01
        result=first_entry(b,d,y)
        self.assertEqual(result['step'],300)
        self.assertEqual(result['recent_block_net_m'],0)
        self.assertGreater(result['recent_block_path_m'],.019)

    def test_bad_inputs_rejected(self):
        b,d,y=self.trace();d[300]=np.nan
        with self.assertRaises(ValueError):first_entry(b,d,y)

    def test_source_cannot_run_past_first_success_to_find_a_cut(self):
        b,d,y=self.trace();d[250]=.01;y[250]=4.
        with self.assertRaisesRegex(ValueError,'first task success'):first_entry(b,d,y)

    def rows(self,n,wins=0,losses=0,sentinel=False):
        return [{'root_seed':i,'valid':True,
                 'control_success':True if sentinel else i>=wins and i<wins+losses,
                 'candidate_success':i!=0 if sentinel and losses else True if sentinel else i<wins} for i in range(n)]

    def test_signal_requires_both_seeds_and_qualified_sentinels(self):
        rec={s:self.rows(12,wins=4) for s in ('6101','6102')}
        ret={s:self.rows(8,sentinel=True) for s in rec}
        self.assertEqual(interpret(rec,ret)['reading'],'CONDITIONAL_TRANSFER_SCREEN_SIGNAL')
        rec['6102']=self.rows(12,wins=1)
        self.assertEqual(interpret(rec,ret)['reading'],'CONDITIONAL_TRANSFER_NOT_ESTABLISHED')

    def test_damage_and_underfilled_are_not_scientific_zero_gain(self):
        rec={s:self.rows(12,wins=4) for s in ('6101','6102')}
        ret={s:self.rows(8,sentinel=True) for s in rec}
        ret['6101']=self.rows(8,losses=1,sentinel=True)
        self.assertEqual(interpret(rec,ret)['reading'],'FINISHING_SENTINEL_DAMAGE')
        ret['6101']=self.rows(8,sentinel=True);rec['6102']=self.rows(11)
        self.assertEqual(interpret(rec,ret)['reading'],'INSUFFICIENT_RECOVERY_OPPORTUNITIES')

    def test_duplicates_and_technical_failures_rejected(self):
        rec={s:self.rows(12) for s in ('6101','6102')};ret={s:self.rows(8,sentinel=True) for s in rec}
        rec['6101'][1]['root_seed']=0
        with self.assertRaises(ValueError):interpret(rec,ret)
        rec['6101']=self.rows(12);rec['6101'][0]['valid']=False
        with self.assertRaises(ValueError):interpret(rec,ret)

    def test_geometry_counts_all_nominal_branches(self):
        b=budget_geometry()
        self.assertEqual(b['nominal_control_steps'],100000)
        self.assertEqual(b['control_source_rollouts_cap'],72)
        self.assertEqual(b['candidate_branches_cap'],40)
        self.assertFalse(b['execution_enabled'])


if __name__=='__main__':unittest.main()
