import unittest
import numpy as np
from research.temporal_policy_edit.model import Patch
from research.local_policy_edit_v2.model import Patch as Original


def bank():
    return {'mean':np.zeros(1),'scale':np.ones(1),'old_z':np.array([[0.]]),'new_z':np.array([[1.],[2.],[3.]]),
            'delta_6101':np.ones((3,6,2),dtype=np.float32),'masks':np.array([np.ones((6,2)),np.vstack([np.ones((3,2)),np.zeros((3,2))]),np.ones((6,2))]),
            'teacher_extra_6101':np.array([[0.]]),'self_extra_6101':np.array([[0.]]),'reset_seeds':np.array([10,10,20])}


class TemporalTests(unittest.TestCase):
    def setUp(self):self.p=Patch(bank(),6101);self.b=np.zeros((6,2),dtype=np.float32)
    def test_stateless_matches_original(self):
        original=Original(bank(),6101)
        for z in ([0.],[.5],[1.],[1.8],[3.]):
            out,info=self.p.apply(z,self.b,'stateless');expected,ei=original.apply(z,self.b,'hardself')
            self.assertTrue(np.array_equal(out,expected));self.assertEqual(info,ei)
    def test_progress_and_terminal_mask(self):
        _,i=self.p.apply([1.],self.b,'sequence');self.assertEqual(i['index'],0)
        out,i=self.p.apply([1.],self.b,'sequence');self.assertEqual(i['index'],1)
        self.assertTrue(np.array_equal(out[3:],self.b[3:]))
    def test_exhaustion_does_not_enter_next_trajectory(self):
        self.p.apply([1.],self.b,'sequence');self.p.apply([1.],self.b,'sequence')
        out,i=self.p.apply([3.],self.b,'sequence')
        self.assertTrue(np.array_equal(out,self.b));self.assertEqual(i['weight'],0.)
    def test_inactive_does_not_consume(self):
        self.p.apply([1.],self.b,'sequence')
        out,i=self.p.apply([0.],self.b,'sequence');self.assertTrue(np.array_equal(out,self.b))
        _,i=self.p.apply([1.],self.b,'sequence');self.assertEqual(i['index'],1)
    def test_old_wins_ties(self):
        out,i=self.p.apply([.5],self.b,'sequence')
        self.assertTrue(np.array_equal(out,self.b));self.assertIsNone(self.p.cursor);self.assertEqual(i['weight'],0.)
    def test_reset_has_no_episode_leak(self):
        self.p.apply([1.],self.b,'sequence');self.p.apply([1.],self.b,'sequence');self.p.reset()
        _,i=self.p.apply([1.],self.b,'sequence');self.assertEqual(i['index'],0)
    def test_unknown_arm_refused(self):
        with self.assertRaises(ValueError):self.p.apply([1.],self.b,'unknown')


if __name__=='__main__':unittest.main()
