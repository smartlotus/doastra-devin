import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from . import preflight_exit_recovery as r


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        base=r.ROOT/'reports/b1_remaining_kaggle_20261025/unit036_preflight_exit001/fixtures'
        base.mkdir(parents=True,exist_ok=True)
        self.c=Path(tempfile.mkdtemp(dir=base));u=self.c/'unit036';(u/'prepared').mkdir(parents=True)
        self.state=dict(schema='b1.segment-controller.v1',automatic_replay=False,next_index=36,
            status='READY_FOR_NEXT_SEGMENT',stop_requested=False,budget=105600,
            committed_units=[{'index':35,'updates':13000}],provider_operations=[],prepared_recovery_events=['old'])
        r.atomic(self.c/'controller.json',self.state)
        r.atomic(self.c/'HOST_RESUME014.json',{'Id':42992,'StartTime':'fixture'})
        r.atomic(u/'PROGRESS.json',{'stage':'predecessor-upload'})
        (u/'prepared/notebook.ipynb').write_text('{}')
        (self.c/'host.resume014.stderr.log').write_text("UnicodeDecodeError\nbatch_bridge\nbatch_bridge failed:")
        self.before=r.sha(self.c/'controller.json')
        for p in (patch.object(r,'CANONICAL',self.c),patch.object(r,'HOST_SHA',r.sha(self.c/'HOST_RESUME014.json')),
                  patch.object(r,'FAILURE_SHA',r.sha(self.c/'host.resume014.stderr.log')),patch.object(r,'quiescent'),patch.object(r,'verify',return_value={'actual':'fixture'})):
            p.start();self.addCleanup(p.stop)

    def test_success_changes_only_recovery_event_and_is_idempotent(self):
        r.recover(self.c,self.before);state=r.load(self.c/'controller.json')
        event=state.pop('prepared_recovery_events');before=dict(self.state);before.pop('prepared_recovery_events')
        self.assertEqual(state,before);self.assertEqual(len(event),2)
        self.assertEqual(r.recover(self.c,self.before)['status'],'ALREADY_REGISTERED_NO_REPLAY')
        self.assertFalse((self.c/'unit036/INTERNAL_PREFLIGHT_STOP.json').exists())

    def test_wrong_sha_stop_and_lifecycle_refuse(self):
        with self.assertRaises(ValueError):r.recover(self.c,'0'*64)
        stop=self.c/'STOP';stop.write_text('stop')
        with self.assertRaises(ValueError):r.recover(self.c,self.before)
        stop.unlink();(self.c/'unit036/lifecycle').mkdir()
        with self.assertRaises(ValueError):r.recover(self.c,self.before)
        self.assertFalse((self.c/'unit036/PREPARED_RESUME.json').exists())

    def test_original_verify_failure_refuses(self):
        with patch.object(r,'verify',side_effect=ValueError('readback drift')):
            with self.assertRaises(ValueError):r.recover(self.c,self.before)
        self.assertEqual(r.sha(self.c/'controller.json'),self.before)

    def test_existing_lock_is_never_removed(self):
        lock=self.c/'controller.json.lock';lock.write_text('other')
        with self.assertRaises(ValueError):r.recover(self.c,self.before)
        self.assertEqual(lock.read_text(),'other')

    def test_journal_then_interruption_recovers_without_new_event(self):
        original=r.atomic
        def fail(path,value,replace=False):
            if Path(path).name=='controller.json':raise OSError('fixture interrupted publication')
            return original(path,value,replace)
        with patch.object(r,'atomic',side_effect=fail):
            with self.assertRaises(OSError):r.recover(self.c,self.before)
        journal=r.sha(self.c/'unit036/PREPARED_RESUME.json')
        r.recover(self.c,self.before)
        self.assertEqual(r.sha(self.c/'unit036/PREPARED_RESUME.json'),journal)
        self.assertEqual(len(r.load(self.c/'controller.json')['prepared_recovery_events']),2)

    def test_owner_and_foreign_campaign_refuse(self):
        with patch.object(r,'quiescent',side_effect=ValueError('owner alive')):
            with self.assertRaises(ValueError):r.recover(self.c,self.before)
        with self.assertRaises(ValueError):r.recover(self.c/'other',self.before)


    def test_failure_log_and_host_drift_refuse(self):
        for name in ('host.resume014.stderr.log','HOST_RESUME014.json'):
            path=self.c/name;prior=path.read_bytes();path.write_bytes(prior+b' ')
            with self.assertRaises(ValueError):r.recover(self.c,self.before)
            path.write_bytes(prior)
        self.assertFalse((self.c/'unit036/PREPARED_RESUME.json').exists())

    def test_registered_operation_and_dispatch_config_refuse(self):
        state=dict(self.state,provider_operations=[dict(unit_id='dose120_seed886103/step3000')])
        r.atomic(self.c/'controller.json',state,replace=True)
        with self.assertRaises(ValueError):r.recover(self.c,r.sha(self.c/'controller.json'))
        r.atomic(self.c/'controller.json',self.state,replace=True)
        (self.c/'unit036/DISPATCH_CONFIG.json').write_text('{}')
        with self.assertRaises(ValueError):r.recover(self.c,self.before)
        self.assertFalse((self.c/'unit036/PREPARED_RESUME.json').exists())

    def test_changed_controller_after_intent_refuses(self):
        r.recover(self.c,self.before)
        changed=r.load(self.c/'controller.json');changed['stop_requested']=True
        r.atomic(self.c/'controller.json',changed,replace=True)
        with self.assertRaises(ValueError):r.recover(self.c,self.before)


if __name__=='__main__':unittest.main()
