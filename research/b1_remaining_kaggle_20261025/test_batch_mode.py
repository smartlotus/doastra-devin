"""Batch closeout uses actual source evidence, never a fabricated browser count."""
import copy
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from . import batch_mode as m
from .test_campaign import Clock
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read


class BatchTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime');self.addCleanup(t.cleanup)
        self.root=Path(t.name);self.nb=self.root/'notebook.ipynb'
        self.source=dict(cells=[dict(cell_type='code',source=['x=1\n'])])
        atomic(self.nb,self.source)
        self.sub=dict(kernel_id=123,version=1,ref='lotus30/exact-batch')
        self.now=datetime.now(timezone.utc);self.policy=m.bind(self.root)
    def sample(self,seconds):
        record=dict(metadata=dict(id=123,currentVersionNumber=1,ref='/code/lotus30/exact-batch'),
                    blob=dict(source=json.dumps(self.source)))
        return dict(before=copy.deepcopy(record),after=copy.deepcopy(record),status=dict(status='COMPLETE'),
            quota=dict(time_used=100,time_reserved=0,total_time_allowed=108000),
            observed_utc=(self.now+timedelta(seconds=seconds)).isoformat())
    def test_exact_terminal_two_samples_accept_without_browser_claim(self):
        values=iter([self.sample(0),self.sample(35)])
        receipt=m.closeout(self.root,self.sub,self.nb,self.policy,lambda *a,**kw:json.dumps(next(values)),sleep=lambda _:None)
        self.assertFalse(receipt['browser_observed']);self.assertNotIn('browser_active_events',receipt)
        self.assertEqual(m.validate_receipt(receipt,self.sub,self.policy,self.nb),receipt)
        atomic(self.policy,dict(m.POLICY,immediate_cancel_available=True),replace=True)
        with self.assertRaises(ValueError):m.validate_receipt(receipt,self.sub,self.policy,self.nb)
    def test_second_sample_transport_retry_preserves_first(self):
        calls=[];sleeps=[]
        def bridge(*args,**kwargs):
            calls.append(kwargs['timeout'])
            if len(calls)==2:raise TimeoutError('secret must not be recorded')
            return json.dumps(self.sample(0 if len(calls)==1 else 35))
        receipt=m.closeout(self.root,self.sub,self.nb,self.policy,bridge,sleep=sleeps.append)
        self.assertEqual(calls,[120,120,120])
        self.assertEqual(read(self.root/'BATCH_TERMINAL_0.json'),self.sample(0))
        errors=list(self.root.glob('BATCH_CLOSEOUT_READ_*_ERROR.json'))
        self.assertEqual(len(errors),1)
        self.assertEqual(read(errors[0])['state'],'UNKNOWN')
        self.assertNotIn('secret',errors[0].read_text())
        self.assertTrue(all(delay<=60 for delay in sleeps))
        self.assertEqual(m.validate_receipt(receipt,self.sub,self.policy,self.nb),receipt)

    def test_exhausted_second_sample_resumes_without_requery_first(self):
        calls=[]
        def failing(*args,**kwargs):
            calls.append(kwargs['timeout'])
            if len(calls)==1:return json.dumps(self.sample(0))
            raise TimeoutError()
        with self.assertRaises(TimeoutError):
            m.closeout(self.root,self.sub,self.nb,self.policy,failing,sleep=lambda _:None)
        self.assertEqual(calls,[120]*4)
        first=(self.root/'BATCH_TERMINAL_0.json').read_bytes()
        old={p.name:p.read_bytes() for p in self.root.glob('BATCH_CLOSEOUT_READ_*')}
        self.assertEqual(len(list(self.root.glob('*_ERROR.json'))),3)
        self.assertFalse((self.root/'BATCH_TERMINAL_1.json').exists())
        resumed=[]
        def good(*args,**kwargs):
            resumed.append(args);return json.dumps(self.sample(35))
        receipt=m.closeout(self.root,self.sub,self.nb,self.policy,good,sleep=lambda _:None)
        self.assertEqual(len(resumed),1)
        self.assertEqual((self.root/'BATCH_TERMINAL_0.json').read_bytes(),first)
        for name,data in old.items():self.assertEqual((self.root/name).read_bytes(),data)
        # Completed reentry validates existing evidence without any new calls.
        again=m.closeout(self.root,self.sub,self.nb,self.policy,
                         lambda *a,**k:self.fail('completed closeout queried again'),sleep=lambda _:None)
        self.assertEqual(again,receipt)

    def test_source_or_terminal_change_is_preserved_and_never_retried(self):
        for field in ('source','status'):
            directory=self.root/field;directory.mkdir()
            first=self.sample(0);changed=self.sample(35)
            if field=='source':changed['after']['metadata']['currentVersionNumber']=2
            else:changed['status']['status']='ERROR'
            values=iter([first,changed]);calls=[]
            def bridge(*args,**kwargs):
                calls.append(args);return json.dumps(next(values))
            with self.assertRaises(ValueError):
                m.closeout(directory,self.sub,self.nb,self.policy,bridge,sleep=lambda _:None)
            self.assertEqual(len(calls),2)
            self.assertEqual(read(directory/'BATCH_TERMINAL_1.json'),changed)
            with self.assertRaises(ValueError):
                m.closeout(directory,self.sub,self.nb,self.policy,
                           lambda *a,**k:self.fail('invalid saved evidence queried again'),sleep=lambda _:None)

    def test_saved_first_source_is_validated_before_any_read(self):
        wrong=self.sample(0);wrong['before']['metadata']['id']=999
        atomic(self.root/'BATCH_TERMINAL_0.json',wrong)
        with self.assertRaises(ValueError):
            m.closeout(self.root,self.sub,self.nb,self.policy,
                       lambda *a,**k:self.fail('invalid first sample queried again'),sleep=lambda _:None)

    def test_wrong_source_identity_reserved_and_growing_usage_reject(self):
        variants=[]
        v=self.sample(35);v['after']['metadata']['id']=124;variants.append(v)
        v=self.sample(35);v['after']['blob']['source']=json.dumps(dict(cells=[dict(cell_type='code',source=['x=2\n'])]));variants.append(v)
        v=self.sample(35);v['quota']['time_reserved']=1;variants.append(v)
        v=self.sample(35);v['quota']['time_used']=101;variants.append(v)
        v=self.sample(35);v['status']['status']='RUNNING';variants.append(v)
        variants.append(self.sample(5))
        for v in variants:
            with self.subTest(value=v):
                with self.assertRaises(ValueError):m.audit_evidence([self.sample(0),v],self.sub,self.nb)
    def test_stop_alert_has_exact_url_and_does_not_claim_cancellation(self):
        clock=Clock();stopped=[]
        with self.assertRaisesRegex(RuntimeError,'MANUAL_CANCEL_REQUIRED'):
            m.supervise(self.root,self.root,self.sub,lambda *a,**k:'RUNNING',lambda _:True,
                lambda p:stopped.append(p),clock=clock,sleep=clock.sleep)
        self.assertEqual(len(stopped),1)
        alert=read(self.root/'MANUAL_CANCEL_REQUIRED.json')
        self.assertEqual(alert['url'],'https://www.kaggle.com/code/lotus30/exact-batch')
        self.assertFalse(alert['automatically_cancelled'])
    def test_transient_read_failure_is_not_replayed_or_terminal(self):
        clock=Clock();calls=[]
        def query(ref,**kw):
            calls.append(ref)
            if len(calls)==1:raise TimeoutError()
            return 'COMPLETE'
        result=m.supervise(self.root,self.root,self.sub,query,lambda _:False,lambda _:None,
            clock=clock,sleep=clock.sleep)
        self.assertEqual(result,'COMPLETE');self.assertEqual(calls,[self.sub['ref']]*2)
        self.assertFalse((self.root/'MANUAL_CANCEL_REQUIRED.json').exists())
    def test_repeated_failure_alerts_and_leaves_unknown(self):
        clock=Clock();stopped=[]
        def query(*a,**kw):raise TimeoutError()
        with self.assertRaisesRegex(RuntimeError,'MANUAL_CANCEL_REQUIRED'):
            m.supervise(self.root,self.root,self.sub,query,lambda _:False,
                lambda p:stopped.append(p),clock=clock,sleep=clock.sleep)
        self.assertEqual(len(stopped),1)
        self.assertEqual(read(self.root/'BATCH_QUERY_ERROR_3.json')['state'],'UNKNOWN')

    def test_unknown_save_alerts_without_inventing_provider_identity(self):
        from . import campaign as c
        from .segment_schedule import build
        unit=build(read(c.CONTRACT),read(c.PREFIX_RECEIPT))['units'][0]
        atomic(self.root/'controller.json',dict(schema='b1.segment-controller.v1',
            status='READY_FOR_FIRST_SEGMENT',stop_requested=False,automatic_replay=False))
        def prepare(unit_id,directory,**kw):
            directory.mkdir();atomic(directory/'BINDING.json',dict(notebook_sha256='a'*64,runtime_revision_sha256='b'*64))
        def lost(controller,prepared,lifecycle,send,**kw):
            atomic(lifecycle/'SAVE_ATTEMPT.json',dict(kernel_ref='lotus30/fixture',automatic_replay=False))
            raise TimeoutError('lost response')
        with patch.object(c,'prepare',side_effect=prepare),patch.object(c,'quota_snapshot',return_value=dict(total=2400,used=0,reserved=0,free=2400)),patch.object(c,'save_next_once',side_effect=lost),patch.object(c,'_venv',return_value='{}'):
            with self.assertRaises(TimeoutError):c.run_unit(self.root,unit,0,None,None,batch=True)
        alert=read(self.root/'unit000/MANUAL_CANCEL_REQUIRED.json')
        self.assertIsNone(alert['submission']['kernel_id'])
        self.assertFalse(alert['submission']['identity_confirmed'])
        self.assertIn('SUBMISSION_UNKNOWN',alert['reason'])

    def test_actual_archive_commit_accepts_authorized_batch_closeout(self):
        from .test_segment_collection import CollectionTests
        from .segment_operation import commit_collected
        fx=CollectionTests('test_real_archive_exports_next_mount_without_advancing_controller')
        fx.setUp();self.addCleanup(fx.doCleanups)
        fx.observe();fx.collect();policy=m.bind(fx.root)
        self.sub=dict(kernel_id=123,version=1,ref='lotus30/unit003');self.source=fx.nb
        values=iter([self.sample(0),self.sample(35)])
        def bridge(*a,**kw):
            value=next(values)
            for side in ('before','after'):value[side]['metadata']['ref']='/code/lotus30/unit003'
            return json.dumps(value)
        receipt=m.closeout(fx.root,self.sub,fx.prepared/'notebook.ipynb',policy,bridge,sleep=lambda _:None)
        path=fx.root/'BATCH_RELEASE.json';atomic(path,receipt)
        state=commit_collected(fx.controller,fx.prepared,fx.lifecycle,fx.root/'accepted',path,
            contract=fx.fx.contract,prefix=fx.fx.prefix)
        self.assertEqual(state['next_index'],1)


if __name__=='__main__':unittest.main()
