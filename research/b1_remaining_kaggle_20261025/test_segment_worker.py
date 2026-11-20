"""Operation/STOP/failure tests; fixture backend is not ACT qualification."""
import copy
from pathlib import Path
import tempfile
import signal
import unittest
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha
from .segment_schedule import build
from .segment_worker import execute


class FakeBackend:
    def __init__(self,*unused):
        self.step=0;self.history=[];self.prior_elapsed=0.;self.platform={'fixture':True}
        self.stop_path=None;self.fail_at=None;self.validations=0
        self.interrupt_validation=False;self.interrupt_save=False
    def restore(self,*unused):
        self.history=[dict(step=0,l1=1.)];return self.step
    def update(self):
        if self.step==self.fail_at:raise RuntimeError('in-flight fixture failure')
        self.step+=1
        if self.stop_path is not None and self.step==2:self.stop_path.touch()
        return dict(loss=1.,gradient_norm=1.,elapsed_s=.01,sampled_windows=4)
    def validate(self):
        if self.interrupt_validation:signal.raise_signal(signal.SIGINT)
        self.validations+=1;self.history.append(dict(step=self.step,l1=.5));return .5
    def save(self,path,elapsed):
        path.write_bytes(b'fixture-capsule')
        if self.interrupt_save:signal.raise_signal(signal.SIGINT)
        return dict(step=self.step,sha256=sha(path),bytes=path.stat().st_size)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).resolve().parents[2]
        self.dataset=root/'.runtime/b1_remaining_kaggle_20261025/original_inputs001'
        self.units=build(read(self.dataset/'cubeplace_contract.json'),
            read(root/'reports/b1_remaining_kaggle_20261025/COMPLETED_PREFIX_001.json'))['units']
        self.tmp=tempfile.TemporaryDirectory(dir=root/'.runtime');self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.backend=FakeBackend();self.count=0
    def factory(self,*args):self.count+=1;return self.backend
    def predecessor(self):
        p=self.root/'old.pt';p.write_bytes(b'old')
        return dict(unit_id=self.units[0]['id'],capsule=str(p),capsule_sha256=sha(p),source_acceptance_sha256='a'*64)
    def run_unit(self,unit,**kw):
        return execute(self.dataset,self.root/'output',unit,runtime_revision_sha256='b'*64,
                       seconds=240,save_reserve_seconds=30,factory=self.factory,**kw)
    def test_initial_zero_has_validation_and_capsule_without_updates(self):
        result=self.run_unit(self.units[0])
        self.assertEqual(result['update_attempts'],0)
        self.assertEqual(result['validation_returns'],1)
        self.assertEqual(result['capsule']['step'],0)
        self.assertFalse(result['provider_committed'])
    def test_stop_saves_partial_without_boundary_validation_or_successor(self):
        self.backend.stop_path=self.root/'output/STOP'
        result=self.run_unit(self.units[1],predecessor=self.predecessor())
        self.assertEqual(result['status'],'PAUSED_LOCAL_ONLY')
        self.assertEqual(result['step'],2);self.assertEqual(self.backend.validations,0)
        self.assertFalse(result['successor_admitted'])
        self.assertEqual(result['update_attempts'],result['update_returns'])
    def test_failed_update_retains_consumption_and_no_checkpoint_claim(self):
        self.backend.fail_at=2
        with self.assertRaises(RuntimeError):self.run_unit(self.units[1],predecessor=self.predecessor())
        result=read(self.root/'output/TERMINAL.json')
        self.assertEqual((result['update_attempts'],result['update_returns']),(3,2))
        self.assertFalse((self.root/'output/LOCAL_CAPSULE.json').exists())
    def test_completed_segment_keeps_history_and_validates_only_new_boundary(self):
        result=self.run_unit(self.units[1],predecessor=self.predecessor())
        self.assertEqual(result['update_returns'],1000)
        self.assertEqual([r['step'] for r in result['validation_history']],[0,1000])
        self.assertEqual(self.backend.validations,1)
        self.assertEqual(result['status'],'UNIT_LOCAL_COMPLETE_PENDING_PROVIDER')
    def test_scope_drift_and_warmstart_fail_before_constructor(self):
        unit=copy.deepcopy(self.units[1]);unit['end_step']=1001
        with self.assertRaises(ValueError):self.run_unit(unit,predecessor=self.predecessor())
        with self.assertRaises(ValueError):self.run_unit(self.units[0],predecessor={'bad':'warmstart'})
        self.assertEqual(self.count,0)
    def test_duplicate_output_cannot_construct_twice(self):
        self.run_unit(self.units[0])
        with self.assertRaises(FileExistsError):self.run_unit(self.units[0])
        self.assertEqual(self.count,1)
    def test_sigint_during_validation_preserves_complete_state_and_pause(self):
        self.backend.interrupt_validation=True
        self.run_unit(self.units[0])
        result=read(self.root/'output/TERMINAL.json')
        self.assertEqual(result['status'],'PAUSED_COMPLETE_LOCAL_ONLY')
        self.assertEqual(result['pause_reason'],'SIGINT')
        self.assertTrue(result['stop_requested'])
        self.assertEqual(result['validation_returns'],1)
        self.assertEqual(result['capsule']['step'],0)
    def test_sigint_during_save_does_not_admit_successor(self):
        self.backend.interrupt_save=True
        self.run_unit(self.units[0])
        result=read(self.root/'output/TERMINAL.json')
        self.assertEqual(result['status'],'PAUSED_COMPLETE_LOCAL_ONLY')
        self.assertTrue(result['stop_requested'])
        self.assertFalse(result['successor_admitted'])

    def test_completed_save_can_use_reserve_before_hard_deadline(self):
        now=[0.]
        original=self.backend.save
        def save(path,elapsed):
            now[0]=220.
            return original(path,elapsed)
        self.backend.save=save
        result=self.run_unit(self.units[0],clock=lambda:now[0])
        self.assertEqual(result['status'],'UNIT_LOCAL_COMPLETE_PENDING_PROVIDER')
        self.assertFalse(result['stop_requested'])
        self.assertIsNone(result['pause_reason'])
        self.assertEqual(result['elapsed_s'],220.)

    def test_save_at_hard_deadline_is_not_accepted(self):
        now=[0.]
        original=self.backend.save
        def save(path,elapsed):
            now[0]=240.
            return original(path,elapsed)
        self.backend.save=save
        result=self.run_unit(self.units[0],clock=lambda:now[0])
        self.assertEqual(result['status'],'PAUSED_COMPLETE_LOCAL_ONLY')
        self.assertEqual(result['pause_reason'],'UNIT_HARD_DEADLINE')


if __name__=='__main__':unittest.main()
