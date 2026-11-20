import unittest
import numpy as np
from .schedule import build, exposure


class ScheduleTests(unittest.TestCase):
    def test_matched_episodes_and_retained_uniform_branches(self):
        actions = {k:np.zeros((80,4)) for k in ('a','b')}
        for a in actions.values(): a[:4,0] = 1
        s = build(list(actions),actions,updates=100)
        self.assertEqual(s, build(list(actions),actions,updates=100))
        for c,t in zip(s['uniform'],s['mixed']):
            self.assertEqual(c['episode_id'],t['episode_id'])
            if t['branch']=='uniform': self.assertEqual(c['start_frame'],t['start_frame'])
            else: self.assertLess(t['start_frame'],4)
        measured = exposure(s,actions)
        self.assertGreater(measured['mixed']['lateral_share'],measured['uniform']['lateral_share'])

    def test_missing_motion_is_rejected_not_substituted(self):
        with self.assertRaises(ValueError): build(['a'],{'a':np.zeros((80,4))})

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError): build(['a','a'],{'a':np.ones((80,4))})


if __name__ == '__main__': unittest.main()
