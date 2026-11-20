"""Real archive acceptance survives host failure without a second provider send."""
import json
import unittest
from datetime import datetime,timezone,timedelta
from unittest.mock import patch
from .test_segment_collection import CollectionTests
from . import batch_mode
from .segment_controller import request_stop,load
from .segment_operation import resume_collected,commit_collected
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.fx=CollectionTests('test_real_archive_exports_next_mount_without_advancing_controller')
        self.fx.setUp();self.addCleanup(self.fx.doCleanups);f=self.fx
        f.observe();f.collect();request_stop(f.controller)
        self.sub=read(f.lifecycle/'SUBMISSION.json');policy=batch_mode.bind(f.root)
        now=datetime.now(timezone.utc);samples=[]
        for seconds in (0,35):
            source=dict(metadata=dict(id=123,currentVersionNumber=1,ref='lotus30/unit003'),
                        blob=dict(source=json.dumps(f.nb)))
            samples.append(dict(before=source,after=source,status=dict(status='COMPLETE'),
                quota=dict(time_used=10,time_reserved=0,total_time_allowed=1000),
                observed_utc=(now+timedelta(seconds=seconds)).isoformat()))
        it=iter(samples)
        receipt=batch_mode.closeout(f.root,self.sub,f.prepared/'notebook.ipynb',policy,
            lambda *a,**kw:json.dumps(next(it)),sleep=lambda _:None)
        self.release=f.root/'RELEASE.json';atomic(self.release,receipt)
        self.error=f.root/'UNIT_ERROR.json';atomic(self.error,dict(submission=self.sub,automatic_replay=False))
        atomic(f.root/'MANUAL_CANCEL_REQUIRED.json',dict(submission=self.sub,reason='HOST_SUPERVISION_ERROR'))
        self.stopped=read(f.controller);self.pin=sha(f.controller)

    def recover(self,pin=None):
        f=self.fx
        return resume_collected(f.controller,f.prepared,f.lifecycle,f.root/'accepted',self.release,
            contract=f.fx.contract,prefix=f.fx.prefix,expected_controller_sha256=pin or self.pin,
            host_error=self.error,old_owner_pids=[987654])

    def test_real_accepted_unit_resumes_once_without_changing_send_or_budget(self):
        with patch('psutil.pid_exists',return_value=False):state=self.recover()
        self.assertEqual(state['next_index'],1);self.assertEqual(len(state['provider_operations']),1)
        self.assertEqual(state['budget'],self.stopped['budget']);self.assertFalse(state['stop_requested'])
        journal=read(self.fx.lifecycle/'HOST_FAILURE_RECOVERY.json')
        self.assertEqual(journal['original_stopped_state'],self.stopped)
        self.assertFalse(journal['provider_resubmitted'])
        f=self.fx
        self.assertEqual(commit_collected(f.controller,f.prepared,f.lifecycle,f.root/'accepted',self.release,
            contract=f.fx.contract,prefix=f.fx.prefix),state)

    def test_user_stop_is_not_removed(self):
        stop=self.fx.root/'STOP';stop.write_text('user')
        with patch('psutil.pid_exists',return_value=False):
            with self.assertRaisesRegex(ValueError,'User STOP'):self.recover()
        self.assertEqual(stop.read_text(),'user');self.assertEqual(load(self.fx.controller),self.stopped)

    def test_interruption_after_recovery_journal_resumes_same_event(self):
        from . import segment_operation as operation
        original=operation.atomic
        def interrupt(path,value,**kwargs):
            if path==self.fx.controller and value.get('stop_requested') is False:
                raise OSError('fixture interruption after journal')
            return original(path,value,**kwargs)
        with patch('psutil.pid_exists',return_value=False),patch.object(operation,'atomic',side_effect=interrupt):
            with self.assertRaises(OSError):self.recover()
        journal_path=self.fx.lifecycle/'HOST_FAILURE_RECOVERY.json';original_journal=journal_path.read_bytes()
        self.assertTrue(load(self.fx.controller)['stop_requested'])
        with patch('psutil.pid_exists',return_value=False):state=self.recover(sha(self.fx.controller))
        self.assertEqual(state['next_index'],1);self.assertEqual(len(state['recovery_events']),1)
        self.assertEqual(journal_path.read_bytes(),original_journal)

    def test_changed_controller_and_live_owner_reject(self):
        with patch('psutil.pid_exists',return_value=False):
            with self.assertRaisesRegex(ValueError,'changed'):self.recover('0'*64)
        with patch('psutil.pid_exists',return_value=True):
            with self.assertRaisesRegex(ValueError,'exited'):self.recover()
        self.assertEqual(load(self.fx.controller),self.stopped)

    def test_changed_archive_prevents_resume(self):
        with (self.fx.download/'RESULTS.tar').open('ab') as f:f.write(b'bad')
        with patch('psutil.pid_exists',return_value=False):
            with self.assertRaisesRegex(ValueError,'archived acceptance'):self.recover()
        self.assertEqual(load(self.fx.controller),self.stopped)

    def test_post_release_failure_without_cancel_alert_can_recover(self):
        (self.fx.root/'MANUAL_CANCEL_REQUIRED.json').unlink()
        atomic(self.error,dict(submission=self.sub,automatic_replay=False,release_verified=True),replace=True)
        with patch('psutil.pid_exists',return_value=False):state=self.recover()
        self.assertEqual(state['next_index'],1)
        self.assertEqual(state['budget'],self.stopped['budget'])

    def test_missing_alert_and_unverified_release_refused(self):
        (self.fx.root/'MANUAL_CANCEL_REQUIRED.json').unlink()
        with patch('psutil.pid_exists',return_value=False):
            with self.assertRaisesRegex(ValueError,'Exact host-failure'):self.recover()
        self.assertEqual(load(self.fx.controller),self.stopped)

    def test_release_flag_cannot_replace_actual_release_proof(self):
        (self.fx.root/'MANUAL_CANCEL_REQUIRED.json').unlink()
        atomic(self.error,dict(submission=self.sub,automatic_replay=False,release_verified=True),replace=True)
        proof=read(self.release);proof['version']=2
        atomic(self.release,proof,replace=True)
        with patch('psutil.pid_exists',return_value=False):
            with self.assertRaises(ValueError):self.recover()
        self.assertEqual(load(self.fx.controller),self.stopped)

if __name__=='__main__':unittest.main()
