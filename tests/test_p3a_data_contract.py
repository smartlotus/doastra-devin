"""CPU checks for success-selected nested datasets and matched exposure semantics."""
import copy
import unittest
import numpy as np
from research.p3a_data_scale.data import select_nested,Sampler,base24_statistics


def rows():
    return [dict(key=str(i),root=300000+i,condition=['home','target_x_p030'][i%2],label_qualified=True,steps=20+i) for i in range(64)]


class DataContractTests(unittest.TestCase):
    def test_first_percondition_rule_strictly_nests24in48(self):
        attempts=rows();attempts[0]['label_qualified']=False
        small,large=select_nested(attempts)
        self.assertEqual(len(small),24);self.assertEqual(len(large),48)
        self.assertNotIn('0',{r['key'] for r in large})
        self.assertTrue({r['key'] for r in small}<={r['key'] for r in large})
        self.assertEqual(sum(r['condition']=='home' for r in small),12)
    def test_unknown_notrun_insufficientyield_cannot_be_filled_from_history(self):
        attempts=rows();attempts[1]['unknown']=True
        with self.assertRaises(ValueError):select_nested(attempts)
        attempts=rows()
        for row in attempts[:20]:row['label_qualified']=False
        with self.assertRaises(ValueError):select_nested(attempts)
    def test_same_condition_stream_fixed_exposure_and_exact_resume(self):
        small,large=select_nested(rows());a=Sampler(small,7101);b=Sampler(large,7101)
        ax=a.draw(512);bx=b.draw(512)
        self.assertEqual([small[e]['condition'] for e,_ in ax],[large[e]['condition'] for e,_ in bx])
        np.testing.assert_array_equal(a.condition_exposure,b.condition_exposure)
        saved=a.state();following=a.draw(200);restored=Sampler(small,7101);restored.restore(saved)
        self.assertEqual(following,restored.draw(200))
        self.assertTrue(all(0<=t<small[e]['steps'] for e,t in ax))
    def test_stats_exclude_terminal_observation_padding_and_other24(self):
        traces=[dict(action_xy=np.array([[1.,2.],[3.,4.]]),joint_state=np.array([[1.]*5,[3.]*5,[999.]*5])) for _ in range(24)]
        stats=base24_statistics(traces)
        self.assertEqual(stats['state']['count'],48);np.testing.assert_array_equal(stats['state']['mean'],[2.]*5)
        np.testing.assert_array_equal(stats['action']['mean'],[2.,3.])
        with self.assertRaises(ValueError):base24_statistics(traces*2)


if __name__=='__main__':unittest.main()
