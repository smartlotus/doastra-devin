"""CPU state pollution, atomic reservations and hold/deadline boundaries."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from research.standard_reset_labeler.rules import TaskHold,screen_exit,replay_errors
from research.standard_reset_labeler.config import CAPS
from research.standard_reset_labeler import budget

ROOT=Path(__file__).resolve().parents[1]


class StandardResetTests(unittest.TestCase):
    def test_firsthit_is_not_one_held_control_and_requires_ten_successors(self):
        task=TaskHold();task.observe(0,False,initial=True);task.observe(1,True)
        self.assertEqual(task.held_controls,0)
        for i in range(2,11):self.assertEqual(task.observe(i,True),'RUNNING')
        self.assertEqual(task.observe(11,True),'FIRST_HIT_AND_HOLD_PASS')
    def test_hold_failure_stops_without_waiting_for_second_opportunity(self):
        task=TaskHold();task.observe(0,False,initial=True);task.observe(20,True)
        self.assertEqual(task.observe(21,False),'HOLD_FAIL')
    def test_latefirsthit_not_hidden_by_hold_incomplete(self):
        task=TaskHold();task.observe(0,False,initial=True);task.observe(995,True)
        for i in range(996,1001):task.observe(i,True)
        self.assertEqual(task.first_hit,995);self.assertEqual(task.held_controls,5)
        self.assertEqual(task.outcome,'HOLD_INCOMPLETE_AT_DEADLINE')
    def test_fullhorizonfailure_invalid_and_censored_are_distinct(self):
        task=TaskHold();self.assertEqual(task.observe(1000,False),'TASK_FAIL')
        self.assertEqual(TaskHold().observe(0,True,initial=True),'INITIAL_SUCCESS_INVALID')
        self.assertEqual(screen_exit([dict(outcome='RESOURCE_CENSORED',label_qualified=False)]*4),'INCOMPLETE')
        self.assertEqual(screen_exit([dict(outcome='TASK_FAIL',label_qualified=False)]*4),'LABELER_SCOPE_NOT_QUALIFIED')
    def test_field_specific_replay_tolerances(self):
        reference={k:0. for k in ['qpos','qvel','mocap_pos','ctrl','block_xy','target_xy','ee_xy','dxy','yaw_error_deg','time']}
        actual=dict(reference);actual['time']=1e-9
        self.assertFalse(replay_errors(reference,actual)['time']['passed'])
        self.assertTrue(replay_errors(reference,actual)['qpos']['passed'])
    def test_atomic_candidate_reservation_and_render_attempt_does_not_steal_pending_native(self):
        folder=ROOT/'.runtime/stdreset_cpu';folder.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(dir=folder) as dirname:
            path=Path(dirname);c=dict(digest='fixture',caps=CAPS,worker_self_cap_s=2180,qualification_remaining_s=300,output_cap_bytes=2*1024**3,free_floor_bytes=0,historical_costs={},inherited_preparation_s=0,v2_preparation_start_unix=time.time())
            with patch.object(budget,'ROOT',path):
                ledger=budget.Budget(path/'run',c)
                try:
                    ledger.begin_trial('candidate',6)
                    pending=ledger.tx.state['pending']['id'];ledger.charge('renders')
                    self.assertEqual(ledger.tx.state['pending']['id'],pending)
                    self.assertEqual(ledger.used['trial_controls'],6)
                    with self.assertRaises(RuntimeError):ledger.begin_trial('repeat',6)
                    ledger.completed_physics['trial']=300;ledger.finish_trial()
                    self.assertIsNone(ledger.tx.state['pending'])
                finally:ledger.close()
            self.assertIn(folder.resolve(),path.resolve().parents)
    def test_authority_before_native_constructor(self):
        import sys
        from research.standard_reset_labeler import worker
        with patch.object(worker,'load_contract',return_value={}),patch.object(worker,'authority',side_effect=PermissionError('scope')):
            with self.assertRaises(PermissionError):worker.execute()
        self.assertNotIn('mujoco',sys.modules)


if __name__=='__main__':unittest.main()
