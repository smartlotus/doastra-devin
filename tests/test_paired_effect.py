import unittest
import numpy as np
from research.paired_effect.evaluate import reading


class ReadingTests(unittest.TestCase):
    def test_signal_requires_both_metrics_and_distinct_resets(self):
        cfg={'informative_threshold':.001,'min_informative':3,'min_informative_resets':2}
        y=np.array([[0,.01],[0,-.02],[0,.03],[0,0],[0,0],[0,0]])
        pred={'pointwise':-y,'differential':y}
        result=reading(cfg,y,pred,np.array([1,1,2,2,3,3]))
        self.assertEqual(result['reading'],'offline_paired_difference_signal')
        self.assertEqual(reading(cfg,y,pred,np.ones(6))['reading'],'offline_paired_difference_not_established')
        pred['pointwise']=y*.5
        self.assertEqual(reading(cfg,y,pred,np.array([1,1,2,2,3,3]))['reading'],'offline_paired_difference_not_established')

    def test_ties_not_informative(self):
        cfg={'informative_threshold':.001,'min_informative':3,'min_informative_resets':2}
        y=np.zeros((6,2));pred={'pointwise':y,'differential':y}
        result=reading(cfg,y,pred,np.array([1,1,2,2,3,3]))
        self.assertEqual(result['informative_contexts'],0)
        self.assertEqual(result['reading'],'offline_paired_difference_not_established')


if __name__=='__main__':unittest.main()
