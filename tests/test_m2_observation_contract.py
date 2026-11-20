"""Toy source-route tests only; no real qualification or native imports."""
from types import SimpleNamespace
import unittest
from research.pusht_observation_m2_20261021.gate import replay_observations, LimitedCalls, API_CAPS, remaining_outer_timer


class Pixels:
    shape = (224, 224, 3)
    dtype = 'uint8'
    def __init__(self, index): self.index = index
    def tobytes(self): return bytes([self.index]) * (224 * 224 * 3)


class World:
    def __init__(self):
        self.index, self.log = 0, []
        self.live = object()
        self.ledger = SimpleNamespace(commit=lambda: self.log.append('commit'))
    def reset(self, seed, delta, kind):
        self.log.append(('reset', kind)); return 0
    def step(self, live, action, kind):
        self.index += 1; self.log.append(('step', kind)); return self.index
    def images(self):
        self.log.append(('images', self.index))
        return {name: Pixels(self.index) for name in ('cam_top','cam_side')}
    def copy_live_to_trial(self, *unused): raise AssertionError('Restored-forward path forbidden')


def fixture():
    return ({'packet': {'seed': 1, 'delta': [0,0]}},
            {'actions': list(range(49)), 'states': list(range(50))},
            {i: {'pixels': {name: Pixels(i) for name in ('cam_top','cam_side')}} for i in (0,1,49)})


class Tests(unittest.TestCase):
    def test_parent_deadline_is_never_reset_or_disabled(self):
        self.assertEqual(remaining_outer_timer((500.,0.),4.),(496.,0.))
        self.assertEqual(remaining_outer_timer((3.,0.),4.),(.001,0.))
        self.assertEqual(remaining_outer_timer((0.,0.),4.),(0.,0.))

    def test_exact_reset_step_read_order_without_restore_forward(self):
        world = World()
        rows = replay_observations(world, *fixture(), lambda expected, actual: {'x': {'passed': expected == actual}})
        self.assertEqual([row['frame'] for row in rows], [0,1,49])
        self.assertEqual(sum(x == ('step','live') for x in world.log),49)
        self.assertEqual(sum(x == 'commit' for x in world.log),49)
        self.assertEqual([x for x in world.log if isinstance(x,tuple) and x[0]=='images'],
                         [('images',0),('images',1),('images',49)])

    def test_numeric_failure_stops_before_further_render_or_controls(self):
        world = World()
        with self.assertRaises(ValueError):
            replay_observations(world, *fixture(), lambda expected, actual: {'x': {'passed': actual != 1}})
        self.assertEqual(world.index,1)
        self.assertNotIn(('images',1),world.log)

    def test_render_boundary_mismatch_is_refused_not_tolerance_relaxed(self):
        world = World(); initial,trace,frames=fixture();frames[1]['pixels']['cam_top']=Pixels(2)
        with self.assertRaises(ValueError):
            replay_observations(world, initial, trace, frames, lambda *x: {'x': {'passed': True}})
        self.assertEqual(world.index,1)

    def test_extra_forward_and_any_setstate_refused_and_originals_restored(self):
        module=SimpleNamespace(**{name: (lambda: None) for name in API_CAPS})
        original=module.mj_forward
        ledger=SimpleNamespace(api=dict.fromkeys(API_CAPS,0),tick=lambda:None,persist=lambda:None)
        with LimitedCalls(module,ledger):
            module.mj_forward()
            with self.assertRaises(ValueError): module.mj_forward()
            with self.assertRaises(ValueError): module.mj_setState()
        self.assertIs(module.mj_forward,original)


if __name__ == '__main__': unittest.main()
