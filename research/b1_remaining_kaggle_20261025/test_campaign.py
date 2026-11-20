"""Local supervisor fixtures; no SDK, GPU or browser calls."""
from datetime import datetime,timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read
from . import campaign as m


class Clock:
    def __init__(self):self.now=0.0;self.after_sleep=None
    def __call__(self):return self.now
    def sleep(self,seconds):
        self.now+=seconds
        if self.after_sleep:self.after_sleep()


class CampaignTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(dir=m.ROOT/'.runtime');self.addCleanup(t.cleanup)
        self.root=Path(t.name);self.unit=self.root/'unit';self.unit.mkdir()
        atomic(self.root/'controller.json',dict(schema='b1.segment-controller.v1',
            status='READY_FOR_FIRST_SEGMENT',stop_requested=False,automatic_replay=False))
        self.sub=dict(kernel_id=123,version=1,ref='lotus30/exact-returned-ref')
        self.stops=[];self.clock=Clock()
        self.control=N(verify_stop_route=lambda *a,**kw:{'fixture':True},
            stop_exact=lambda submission,**kw:self.stops.append((submission,kw)) or {'requested':True},
            observe_release=lambda *a,**kw:None)
    def supervise(self,query,deadline=100):
        return m.supervise(self.root,self.unit,self.sub,self.control,deadline,
                           query=query,clock=self.clock,sleep=self.clock.sleep)

    def test_stop_during_running_unit_targets_exact_saved_identity(self):
        queried=[]
        def query(ref,**kw):queried.append(ref);return 'RUNNING'
        self.clock.after_sleep=lambda:(self.root/'STOP').touch()
        with self.assertRaisesRegex(RuntimeError,'USER_STOP'):self.supervise(query)
        self.assertLessEqual(self.clock.now,5)
        self.assertEqual(queried,[self.sub['ref']]);self.assertEqual(self.stops[0][0],self.sub)
        self.assertTrue(read(self.root/'controller.json')['stop_requested'])
        m.stop_known(self.unit,self.sub,self.control,'cleanup')
        self.assertEqual(len(self.stops),1)

    def test_transient_read_failure_repolls_same_task_without_stopping(self):
        calls=[]
        def query(ref,**kw):
            calls.append(ref)
            if len(calls)==1:raise TimeoutError()
            return 'COMPLETE'
        self.assertEqual(self.supervise(query),'COMPLETE')
        self.assertEqual(calls,[self.sub['ref']]*2);self.assertEqual(self.stops,[])

    def test_sdk_intermediate_statuses_are_observed_until_terminal(self):
        sequence=['NEW_SCRIPT','CANCEL_REQUESTED','CANCEL_ACKNOWLEDGED']
        with patch.object(m,'_venv',side_effect=[json.dumps({'status':s}) for s in sequence]) as bridge:
            self.assertEqual(self.supervise(m.kernel_status),'CANCEL_ACKNOWLEDGED')
        self.assertEqual(bridge.call_count,3)
        self.assertFalse(self.stops)
        self.assertFalse(list(self.unit.glob('STATUS_FAILURE_*.json')))

    def test_unknown_status_is_not_treated_as_completion(self):
        with patch.object(m,'_venv',return_value=json.dumps({'status':'UNRECOGNIZED'})):
            with self.assertRaisesRegex(RuntimeError,'Malformed/unknown'):
                m.kernel_status(self.sub['ref'])

    def test_two_read_failures_stop_once_and_never_report_terminal(self):
        def query(*a,**kw):raise TimeoutError()
        with self.assertRaisesRegex(RuntimeError,'Repeated status failure'):self.supervise(query)
        self.assertEqual(len(self.stops),1)
        self.assertEqual(read(self.unit/'STATUS_FAILURE_2.json')['provider_state'],'UNKNOWN')

    def test_separate_transient_failures_keep_distinct_journals(self):
        sequence=iter([TimeoutError(), 'RUNNING', TimeoutError(), 'COMPLETE'])
        def query(*a,**kw):
            value=next(sequence)
            if isinstance(value,Exception):raise value
            return value
        self.assertEqual(self.supervise(query),'COMPLETE')
        self.assertTrue((self.unit/'STATUS_FAILURE_2.json').exists());self.assertFalse(self.stops)

    def test_lease_boundary_has_no_extra900second_grace(self):
        with self.assertRaisesRegex(RuntimeError,'LEASE_BOUNDARY'):
            self.supervise(lambda *a,**kw:'RUNNING',deadline=12)
        self.assertEqual(self.clock.now,12);self.assertEqual(len(self.stops),1)

    def test_stop_attempt_still_calls_backend_when_local_disk_fails(self):
        with patch.object(m,'atomic',side_effect=OSError('fixture disk')):
            with self.assertRaises(OSError):m.stop_known(self.unit,self.sub,self.control,'fixture')
        self.assertEqual(len(self.stops),1)

    def test_default_run_refuses_before_directory_or_provider(self):
        target=self.root/'campaign'
        with self.assertRaisesRegex(RuntimeError,'Host-approved'):m.run(target)
        self.assertFalse(target.exists())

    def test_release_requires_real_exact_fresh_zero_active_receipt(self):
        since=datetime.now(timezone.utc);path=self.root/'observed.json'
        value=dict(schema='doastra.kaggle.release-confirmation.v1',kernel_ref=self.sub['ref'],
            kernel_id=123,version=1,release_confirmed=True,browser_terminal='Complete',
            browser_active_events=0,public_api_status='COMPLETE',kernel_deleted=False,resubmitted=False,
            observed_utc=since.isoformat(),public_api_observed_utc=since.isoformat())
        atomic(path,value);self.control.observe_release=lambda *a,**kw:path
        self.assertEqual(m.browser_release_receipt(self.control,self.sub,'COMPLETE',since),value)
        for change in ({'browser_active_events':1},{'version':2},{'observed_utc':'2020-01-01T00:00:00+00:00'}):
            atomic(path,dict(value,**change),replace=True)
            with self.assertRaises(ValueError):m.browser_release_receipt(self.control,self.sub,'COMPLETE',since)

    def test_raw_sdk_response_can_identify_task_for_cleanup_after_parent_failure(self):
        atomic(self.unit/'SAVE_RESPONSE_RAW.json',dict(kernelId=123,versionNumber=1,ref='/code/'+self.sub['ref']))
        self.assertEqual(m.known_submission(self.unit),self.sub)

    def test_run_unit_accepts2400quota_and_stops_when_release_observation_fails(self):
        from .segment_schedule import build
        unit=build(read(m.CONTRACT),read(m.PREFIX_RECEIPT))['units'][0]
        def prepare(unit_id,directory,**kw):
            directory.mkdir();atomic(directory/'BINDING.json',dict(notebook_sha256='a'*64,runtime_revision_sha256='b'*64))
        def saved(controller,prepared,lifecycle,send,**kw):atomic(lifecycle/'SUBMISSION.json',self.sub)
        def fail_release(*a,**kw):raise RuntimeError('release unavailable')
        self.control.observe_release=fail_release
        with patch.object(m,'prepare',side_effect=prepare),patch.object(m,'quota_snapshot',return_value=dict(total=2400,used=0,reserved=0,free=2400)),patch.object(m,'save_next_once',side_effect=saved),patch.object(m,'supervise',return_value='COMPLETE'):
            with self.assertRaisesRegex(RuntimeError,'release unavailable'):
                m.run_unit(self.root,unit,0,self.control,None)
        self.assertEqual(len(self.stops),1)
        budget=read(self.root/'unit000/BUDGET_SNAPSHOT.json')['rolling_plan']
        self.assertTrue(budget['next_unit_quota_admissible'])
        self.assertEqual(read(self.root/'unit000/PROGRESS.json')['stage'],'submitted')
        self.assertFalse(read(self.root/'unit000/UNIT_ERROR.json')['release_verified'])


if __name__=='__main__':unittest.main()
