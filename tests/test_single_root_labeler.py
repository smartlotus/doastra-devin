"""Targeted CPU successor tests; real restore qualification is reused unchanged."""
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest
import numpy as np
from research.single_root_labeler import budget
from research.single_root_labeler.config import CALL_CAPS
from research.single_root_labeler.rules import registered_prefixes,CutSelector,live_path_take,final_exit

ROOT=Path(__file__).resolve().parents[1]


class SingleRootTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'.runtime/single_root_cpu';base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.root=Path(self.temp.name);self.run=self.root/'run'
        self.c=dict(digest='fixture',call_caps=CALL_CAPS,worker_compute_wall_cap_s=1340,
            output_cap_bytes=512*1024**2,parent_retained_bytes=0,disk_floor_bytes=0,historical_costs={'old_science_s':326.125})
        self.patcher=patch.object(budget,'ROOT',self.root);self.patcher.start();self.ledger=budget.Budget(self.run,self.c)
    def tearDown(self):
        self.ledger.close();self.patcher.stop()
        self.assertIn((ROOT/'.runtime/single_root_cpu').resolve(),self.root.resolve().parents);self.temp.cleanup()
    def test_one_unopened_root_two_conditions_not_old_unknown(self):
        rows=registered_prefixes();self.assertEqual([r['root'] for r in rows],[2036102011]*2)
        self.assertEqual([r['condition']['id'] for r in rows],['home','target_x_p030'])
    def test_generation_one_durable_reservation_hooks_confirm_in_memory(self):
        b=self.ledger;b.begin_generation();before=(self.run/'generation_transactions/LEDGER.json').read_bytes()
        for key,count in b.GENERATION.items():b.charge(key,count)
        self.assertEqual((self.run/'generation_transactions/LEDGER.json').read_bytes(),before)
        b.finish_generation();self.assertEqual(b.generations.state['charged'],b.generations.state['confirmed'])
        self.assertEqual(b.actual['unet_forwards'],100)
    def test_partial_generation_confirmed_and_unknown_stay_separate(self):
        b=self.ledger;b.begin_generation();b.charge('cnn_forwards');b.charge('unet_forwards',40);b.abort_generation()
        row=b.generations.state['transactions'][0];self.assertEqual(row['unknown']['unet_forwards'],60)
        self.assertEqual(b.actual['unet_forwards'],100)
        with self.assertRaises(RuntimeError):b.begin_generation()
    def test_model_subcall_without_durable_generation_is_refused(self):
        with self.assertRaises(RuntimeError):self.ledger.charge('cnn_forwards')
        self.assertEqual(self.ledger.actual['cnn_forwards'],0)
    def test_control_journal_commit_failure_stops_next_physics(self):
        b=self.ledger;b.live_step();b.actual_python_steps['live']=50
        with patch.object(b.controls,'writer',side_effect=TimeoutError('commitblocked')):
            with self.assertRaises(TimeoutError):b.commit_control(dict(state=np.array([1.]),action=np.array([0.,0.])))
        self.assertEqual(len(list((self.run/'control_journal').glob('*.npz'))),1)
        with self.assertRaises(RuntimeError):b.live_step()
        self.assertEqual(b.actual['live_controls'],1)
    def test_selection_past_only_and_livepath_cap(self):
        s=CutSelector();self.assertFalse(any(s.observe(.014,7) for _ in range(6)))
        self.assertTrue(s.observe(.014,7));self.assertFalse(s.observe(.014,7))
        self.assertEqual(live_path_take(429,0,119,100),1)
    def test_single_state_outcomes_do_not_claim_two_state_or_teacher_qualification(self):
        teacher=dict(controller='teacher',valid=True,success=False);primitive=dict(controller='primitive',valid=True,success=True)
        self.assertEqual(final_exit(2,1,[teacher,primitive]),'SINGLE_STATE_RESCUE_WITNESS')
        teacher['success']=True;self.assertEqual(final_exit(2,1,[teacher,primitive]),'SINGLE_STATE_FEASIBLE_NO_REPLACEMENT_GAIN')
        primitive['success']=False;self.assertEqual(final_exit(2,1,[teacher,primitive]),'NO_RESCUE_WITNESS_AT_THIS_STATE')
        self.assertEqual(final_exit(2,0,[]),'SCOPE_NOT_OBSERVED')
    def test_authority_before_runtime(self):
        import sys
        from research.single_root_labeler import worker
        with patch.object(worker,'load_contract',return_value=self.c),patch.object(worker,'check_authority',side_effect=PermissionError('scope')):
            with self.assertRaises(PermissionError):worker.execute()
        self.assertNotIn('torch',sys.modules);self.assertNotIn('mujoco',sys.modules)


if __name__=='__main__':unittest.main()
