"""Bounded science cost and lifecycle tests; no actual model or native calls."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from research.matched_labeler_science.config import CALL_CAPS
from research.matched_labeler_science import budget
from research.matched_labeler.budget import read

ROOT=Path(__file__).resolve().parents[1]


class ScienceBudgetTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'.runtime/matched_science_cpu_fixtures';base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.root=Path(self.temp.name);self.run=self.root/'run'
        self.c=dict(digest='fixture',call_caps=CALL_CAPS,parent_actual=dict(live_controls=12),
            parent_remaining={key:CALL_CAPS[key] for key in ['live_controls','trial_controls','trial_physics','generations','environment_constructors']},
            worker_compute_wall_cap_s=3500,parent_retained_bytes=100,output_cap_bytes=1024**3,disk_floor_bytes=0)
        self.scope=patch.object(budget,'ROOT',self.root);self.scope.start()

    def tearDown(self):
        self.scope.stop()
        self.assertIn((ROOT/'.runtime/matched_science_cpu_fixtures').resolve(),self.root.resolve().parents)
        self.temp.cleanup()

    def test_trial_is_fully_precharged_and_cannot_reenter_pending_work(self):
        b=budget.Budget(self.run,self.c);b.begin_trial('one',429)
        self.assertEqual(b.actual['trial_controls'],429);self.assertEqual(b.actual['trial_physics'],21450)
        with self.assertRaises(RuntimeError):b.begin_trial('one',429)
        with self.assertRaises(RuntimeError):b.finish_trial()
        b.actual_python_steps['trial']=21450;b.finish_trial();self.assertIsNone(b.pending_trial)

    def test_inherited_parent_cost_not_reset_and_no_second_constructor(self):
        b=budget.Budget(self.run,self.c);b.charge('environment_constructors');b.live_step()
        state=read(self.run/'BUDGET.json')
        self.assertEqual(state['parent_actual']['live_controls'],12)
        self.assertEqual(state['parent_remaining_after_science']['live_controls'],2079)
        with self.assertRaises(budget.Exhausted):b.charge('environment_constructors')

    def test_trial_caps_are_not_borrowed_from_unused_live_budget(self):
        b=budget.Budget(self.run,self.c);b.actual['trial_controls']=164735
        with self.assertRaises(budget.Exhausted):b.begin_trial('over',2)
        self.assertEqual(b.actual['live_controls'],0)

    def test_science_wall_and_STOP_refuse_without_new_reservations(self):
        clock=[0.];b=budget.Budget(self.run,self.c,clock=lambda:clock[0]);clock[0]=3500
        with self.assertRaises(budget.Exhausted):b.charge('generations')
        self.run.mkdir();(self.run/'STOP').write_text('fixture',encoding='utf8');clock[0]=1
        with self.assertRaises(InterruptedError):b.charge('live_controls')
        self.assertEqual(sum(b.actual.values()),0)

    def test_scope_is_checked_before_runtime_or_native_imports(self):
        import sys
        from research.matched_labeler_science import worker
        with patch.object(worker,'load_contract',return_value=self.c),patch.object(worker,'check_authority',side_effect=PermissionError('not scoped')):
            with self.assertRaises(PermissionError):worker.execute()
        self.assertNotIn('torch',sys.modules);self.assertNotIn('mujoco',sys.modules)


if __name__=='__main__':unittest.main()
