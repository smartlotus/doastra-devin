import unittest
import numpy as np
from .timing_analysis import decompose


class TimingTests(unittest.TestCase):
    def fixture(self):
        n=6
        a=dict(action=np.zeros((n,4)),phase=np.array(['lift']*3+['transport']*3),time=np.arange(n+1)/10,
            object_pose=np.array([[0.,0.,.05]]*(n+1)),goal_pose=np.array([[0.,0.,.012]]*(n+1)),
            ee_pose=np.array([[0.,0.,.085]]*(n+1)),linear_speed=np.array([0.,0.,0.,0.,.04,0.,.04]),
            angular_speed=np.zeros(n+1),fixed_contact=np.ones(n+1,dtype=bool),
            moving_contact=np.ones(n+1,dtype=bool),table_contact=np.zeros(n+1,dtype=bool),
            jaw_open=np.zeros(n+1,dtype=bool))
        spec=dict(control_hz=10,cube_half_size=.012,lift_height=.03,max_linear_speed=.025,max_angular_speed=.5)
        return a,spec

    def test_intervals_use_post_action_state_and_isolate_speed_exit(self):
        a,s=self.fixture();d=decompose(a,s)
        self.assertEqual([(q['start'],q['end']) for q in d['intervals']],[(1,3),(5,5)])
        q=d['intervals'][0]
        self.assertEqual(q['after']['not_ready'],['linear_stable'])
        self.assertEqual(q['after']['action_index'],3)
        self.assertEqual(q['after']['action_phase'],'transport')
        self.assertAlmostEqual(q['timestamp_span'],.2)
        self.assertAlmostEqual(q['accepted_tick_credit'],.3)

    def test_frame_zero_does_not_latch_lift(self):
        a,s=self.fixture();a['fixed_contact'][1:]=False
        d=decompose(a,s)
        self.assertFalse(any(t['components']['historical_lifted'] for t in d['ticks']))

    def test_non_original_clock_rejected(self):
        a,s=self.fixture();a['time'][3]+=.001
        with self.assertRaisesRegex(ValueError,'ACCEPTED_CLOCK'):decompose(a,s)


if __name__=='__main__':unittest.main()
