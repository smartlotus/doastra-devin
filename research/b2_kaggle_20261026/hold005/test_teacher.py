from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np
from .teacher import create_teacher,HOLD_TICKS
from .task_spec import TaskSpec


def truth(ee=(.24,0.,.085)):
    return SimpleNamespace(object_pose=[.24,0.,.08,1.,0.,0.,0.],
                           goal_pose=[.24,.065,.012,1.,0.,0.,0.],ee_pose=[*ee,1.,0.,0.,0.])


def at_boundary(teacher):
    base=getattr(teacher,'original',teacher)
    base.phase='lift';base.ticks=11;base.grasp_xy=np.array([.24,0.])


class TeacherTests(unittest.TestCase):
    def test_control_is_original_class(self):
        from .original_teacher import ScriptedExpert
        self.assertIs(type(create_teacher('original_place')),ScriptedExpert)

    def test_only_five_extra_fixed_commands_then_original_transport(self):
        control=create_teacher('original_place');candidate=create_teacher('stationary_hold5')
        at_boundary(control);at_boundary(candidate);target=np.array([.24,0.,.085])
        np.testing.assert_array_equal(control.action(truth(),target),candidate.action(truth(),target))
        self.assertEqual(candidate.phase,'b2_stationary_hold5')
        for i in range(HOLD_TICKS):
            self.assertEqual(candidate.original.ticks,0)
            self.assertEqual(candidate.phase,'b2_stationary_hold5')
            # Perturbed Truth must not turn hold into feedback correction.
            np.testing.assert_array_equal(candidate.action(truth((0,0,0)),target),[0,0,0,1])
        self.assertEqual(candidate.phase,'transport')
        self.assertEqual(candidate.hold_queries,5)
        np.testing.assert_array_equal(control.action(truth(),target),candidate.action(truth(),target))
        self.assertEqual(candidate.original.ticks,control.ticks)

    def test_prefix_actions_identical_across_original_phases(self):
        for phase in ('approach','descend','close','lift','transport','lower','release','retreat'):
            control=create_teacher('original_place');candidate=create_teacher('stationary_hold5')
            for base in (control,candidate.original):base.phase=phase;base.ticks=2
            for _ in range(3):
                np.testing.assert_array_equal(control.action(truth(),[.22,-.04,.09]),candidate.action(truth(),[.22,-.04,.09]))

    def test_lift_trigger_requires_both_timer_and_geometry(self):
        c=create_teacher('stationary_hold5');at_boundary(c)
        c.action(truth((.24,0,.02)),[.24,0,.085]);self.assertFalse(c.hold_inserted)
        c=create_teacher('stationary_hold5');at_boundary(c);c.original.ticks=9
        c.action(truth(),[.24,0,.085]);self.assertFalse(c.hold_inserted)

    def test_task_and_arm_cannot_be_changed(self):
        for spec in (replace(TaskSpec(),task='cube_lift'),replace(TaskSpec(),max_steps=245),replace(TaskSpec(),stable_seconds=.3)):
            with self.assertRaises(ValueError):create_teacher('stationary_hold5',spec)
        with self.assertRaises(ValueError):create_teacher('hold7')

    def test_hold_is_query_not_fabricated_accepted_count(self):
        c=create_teacher('stationary_hold5');at_boundary(c)
        c.action(truth(),[.24,0,.085]);c.action(truth(),[.24,0,.085])
        self.assertEqual(c.hold_queries,1)
        self.assertFalse(hasattr(c,'accepted_controls'))
        # An environment rejection must terminate the owner episode, never retry
        # teacher.action and call the rejected query an accepted hold tick.


if __name__=='__main__':unittest.main()
