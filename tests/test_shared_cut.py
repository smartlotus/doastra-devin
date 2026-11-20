import unittest
import numpy as np
from research.shared_cut.model import Patch
from tests.test_temporal_policy_edit import bank
from research.local_policy_edit_v2.model import Patch as Hard


class SharedCutTests(unittest.TestCase):
    def setUp(self):self.p=Patch(bank(),6101);self.b=np.zeros((6,2),dtype=np.float32)
    def test_base_never_corrects(self):
        for first in (False,True):
            out,info=self.p.apply([1.],self.b,'base',first=first)
            self.assertTrue(np.array_equal(out,self.b));self.assertEqual(info['weight'],0)
    def test_one_first_matches_persistent(self):
        a,ia=self.p.apply([1.],self.b,'one',first=True);b,ib=self.p.apply([1.],self.b,'persistent',first=True)
        self.assertTrue(np.array_equal(a,b));self.assertEqual(ia,ib)
    def test_one_later_exact_base(self):
        out,info=self.p.apply([1.],self.b,'one',first=False)
        self.assertTrue(np.array_equal(out,self.b));self.assertEqual(info['weight'],0)
    def test_persistent_exact_existing_rule(self):
        expected=Hard(bank(),6101)
        for z in ([0.],[1.],[1.8],[3.]):
            a,i=self.p.apply(z,self.b,'persistent');b,j=expected.apply(z,self.b,'hardself')
            self.assertTrue(np.array_equal(a,b));self.assertEqual(i,j)
    def test_inactive_first_not_forced(self):
        out,info=self.p.apply([0.],self.b,'one',first=True)
        self.assertTrue(np.array_equal(out,self.b));self.assertEqual(info['weight'],0)
    def test_terminal_mask_preserved(self):
        out,_=self.p.apply([2.],self.b,'one',first=True);self.assertTrue(np.array_equal(out[3:],self.b[3:]))
    def test_invalid_arm_refused(self):
        with self.assertRaises(ValueError):self.p.apply([1.],self.b,'unknown')


if __name__=='__main__':unittest.main()
