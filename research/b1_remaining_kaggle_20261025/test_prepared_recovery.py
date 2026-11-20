"""Local recovery transaction tests; real predecessor verification is separate."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import prepared_recovery as m
from . import campaign as c
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha,digest


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(dir=m.ROOT/'.runtime');self.addCleanup(temp.cleanup)
        self.root=Path(temp.name);self.unit=self.root/'unit001';self.unit.mkdir()
        self.controller=self.root/'controller.json'
        self.state=dict(schema='b1.segment-controller.v1',automatic_replay=False,
            stop_requested=True,status='STOP_REQUESTED_NO_SUCCESSOR',next_index=1,
            committed_units=[{'unit_id':'initial0'}],provider_operations=[],budget=105600)
        atomic(self.controller,self.state)
        atomic(self.unit/'INTERNAL_PREFLIGHT_STOP.json',dict(controller_snapshot=self.state,
            reason='INTERNAL_PREDECESSOR_READBACK_GATE_REPAIR',user_stop=False,owner_pids=[123456]))
        atomic(self.unit/'UNIT_RESULT.json',dict(status='STOP_REQUESTED_NO_SUBMISSION'))
        (self.unit/'prepared').mkdir();(self.unit/'prepared/notebook.ipynb').write_text('{}')
        self.hash=sha(self.controller)
        self.evidence=dict(dataset_ref='owner/pinned/1')
        self.addCleanup(patch.stopall)
        patch.object(m,'verify',return_value=self.evidence).start()
        patch('psutil.pid_exists',return_value=False).start()

    def test_resume_preserves_budget_ledger_and_original_stop_evidence(self):
        before=sha(self.unit/'INTERNAL_PREFLIGHT_STOP.json')
        result=m.resume(self.root,self.hash)
        self.assertFalse(result['stop_requested']);self.assertEqual(result['next_index'],1)
        for key in ('committed_units','provider_operations','budget'):
            self.assertEqual(result[key],self.state[key])
        self.assertEqual(before,sha(self.unit/'INTERNAL_PREFLIGHT_STOP.json'))
        self.assertEqual(result['prepared_recovery_events'],[digest(read(self.unit/'PREPARED_RESUME.json'))])
        with self.assertRaises(ValueError):m.resume(self.root,self.hash)

    def test_user_stop_or_active_owner_or_wrong_hash_refuses(self):
        (self.root/'STOP').touch()
        with self.assertRaises(ValueError):m.resume(self.root,self.hash)
        (self.root/'STOP').unlink()
        with patch('psutil.pid_exists',return_value=True):
            with self.assertRaises(ValueError):m.resume(self.root,self.hash)
        with self.assertRaises(ValueError):m.resume(self.root,'0'*64)
        self.assertEqual(read(self.controller),self.state)

    def test_changed_controller_or_failed_verification_does_not_resume(self):
        atomic(self.controller,dict(self.state,budget=999),replace=True)
        with self.assertRaises(ValueError):m.resume(self.root,sha(self.controller))
        atomic(self.controller,self.state,replace=True)
        with patch.object(m,'verify',side_effect=ValueError('corrupt predecessor')):
            with self.assertRaises(ValueError):m.resume(self.root,self.hash)
        self.assertFalse((self.unit/'PREPARED_RESUME.json').exists())

    def test_interruption_after_journal_reuses_same_journal(self):
        original=m.atomic
        def fail_controller(path,value,**kw):
            if Path(path)==self.controller:raise OSError('simulated interruption')
            return original(path,value,**kw)
        with patch.object(m,'atomic',side_effect=fail_controller):
            with self.assertRaises(OSError):m.resume(self.root,self.hash)
        journal=read(self.unit/'PREPARED_RESUME.json')
        result=m.resume(self.root,self.hash)
        self.assertEqual(read(self.unit/'PREPARED_RESUME.json'),journal)
        self.assertEqual(result['prepared_recovery_events'],[digest(journal)])

    def test_reuse_does_not_prepare_or_upload_and_checks_fresh_quota(self):
        m.resume(self.root,self.hash)
        atomic(self.unit/'prepared/BINDING.json',{})
        with patch.object(c,'prepare') as prepare,patch.object(c,'upload_predecessor') as upload, \
                patch.object(c,'quota_snapshot',return_value=dict(total=108000,used=108000,reserved=0,free=0)), \
                patch.object(c,'plan_next',return_value=dict(next_unit_quota_admissible=False)):
            result=c.run_unit(self.root,dict(id='dose30_seed886102/step1000'),1,None,None,
                              batch=True,reuse_prepared=True)
        self.assertEqual(result['status'],'QUOTA_GUARD_STOPPED_CAMPAIGN')
        prepare.assert_not_called();upload.assert_not_called()
        self.assertFalse((self.unit/'lifecycle').exists())


if __name__=='__main__':unittest.main()
