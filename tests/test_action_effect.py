import unittest
import numpy as np
from research.action_effect.data import progress_value
from research.action_effect.model import sample_indices,metrics


class ActionEffectTests(unittest.TestCase):
    def test_progress_zero_and_worse(self):
        self.assertEqual(float(progress_value(np.array([.015]),np.array([5.]))[0]),np.log(2))
        self.assertGreater(float(progress_value(np.array([.03]),np.array([5.]))[0]),float(progress_value(np.array([.015]),np.array([5.]))[0]))
    def test_grouped_sampler(self):
        rng=np.random.default_rng(6101);groups=[np.array([0,1]),np.array([2,3])]
        idx=sample_indices(rng,groups,40);self.assertTrue(set(idx).issubset({0,1,2,3}))
    def test_macro_metrics(self):
        y=np.array([1.,3.,1.,3.]);p=np.array([1.,2.,2.,3.]);m=metrics(y,p,np.array([10,10,20,20]))
        self.assertAlmostEqual(m['macro_rmse'],2**-0.5)
        self.assertEqual(set(m['per_reset']),{'10','20'})


if __name__=='__main__':unittest.main()
