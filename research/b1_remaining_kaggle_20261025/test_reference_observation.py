import copy
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from research.pusht_formal_act_20261024.portable_unit.manifest import atomic,read,sha
from . import test_accept_mounted_reference as fixtures
from . import observe_mounted_reference as observer
from .reference_outputs import download,PREFIX,PATTERN


class Clock:
    def __init__(self):self.now=0;self.waits=[]
    def __call__(self):return self.now
    def sleep(self,seconds):self.waits.append(seconds);self.now+=seconds


class Api:
    def __init__(self,tokens=('',)):self.calls=[];self.tokens=iter(tokens)
    def kernels_output(self,ref,**kwargs):
        self.calls.append((ref,kwargs))
        output=Path(kwargs['path'])/PREFIX/('part'+str(len(self.calls))+'.json')
        output.parent.mkdir(parents=True,exist_ok=True);output.write_text('{}')
        return [str(output)],next(self.tokens)


class ObservationTests(unittest.TestCase):
    def setUp(self):
        self.f=fixtures.MountedAcceptanceTests('test_actual_cpu_archive_accepts_state_without_implying_release_or_formal_training')
        self.f.setUp();self.addCleanup(self.f.doCleanups)
        self.root=self.f.prepared.parent
        self.submission=self.root/'submission.json';atomic(self.submission,self.f.submission)
        self.clock=Clock()
        patched=patch.object(observer,'NOTEBOOK_SHA',sha(self.f.prepared/'notebook.ipynb'))
        patched.start();self.addCleanup(patched.stop)

    def observe(self,fetch,seconds=100):
        return observer.observe(self.f.prepared,self.submission,self.root/'observer',seconds=seconds,
            fetch=fetch,clock=self.clock,sleep=self.clock.sleep)

    def test_transient_query_failure_keeps_same_job_until_terminal(self):
        calls=[]
        def fetch(ref,timeout):
            calls.append(ref)
            if len(calls)==1:raise RuntimeError('temporary unavailable')
            return self.f.snapshot
        result=self.observe(fetch)
        self.assertEqual(result['status'],'TERMINAL_OBSERVED_NOT_ACCEPTED')
        self.assertFalse(result['resource_release_verified'])
        self.assertEqual(len(set(calls)),1);self.assertEqual(self.clock.waits,[30])
        with self.assertRaises(FileExistsError):self.observe(fetch)
        self.assertEqual(len(calls),2)

    def test_running_until_deadline_remains_unknown_and_never_restarts(self):
        value=copy.deepcopy(self.f.snapshot);value['status']['status']='RUNNING'
        result=self.observe(lambda ref,timeout:value,seconds=65)
        self.assertEqual(result['status'],'OBSERVATION_WINDOW_ENDED_CLOUD_STATE_UNKNOWN')
        self.assertEqual(self.clock.now,65);self.assertEqual(self.clock.waits,[30,35])
        self.assertFalse((self.root/'observer/TERMINAL_SNAPSHOT.json').exists())

    def test_malformed_status_is_unknown_then_same_job_can_complete(self):
        values=[]
        for status in (None,{}, {'status':[]}):
            value=copy.deepcopy(self.f.snapshot);value['status']=status;values.append(value)
        values.append(self.f.snapshot);sequence=iter(values)
        result=self.observe(lambda ref,timeout:next(sequence),seconds=400)
        self.assertEqual(result['provider_status'],'COMPLETE')
        self.assertEqual(self.clock.waits,[30,60,120])

    def test_changed_provider_identity_stops_observing_without_acceptance(self):
        value=copy.deepcopy(self.f.snapshot);value['after']['metadata']['currentVersionNumber']=2
        result=self.observe(lambda ref,timeout:value)
        self.assertEqual(result['status'],'IDENTITY_MISMATCH_NO_REPLAY')
        self.assertTrue(result['cloud_state_unknown']);self.assertFalse(self.clock.waits)

    def test_cancel_acknowledgement_is_terminal_but_not_release(self):
        value=copy.deepcopy(self.f.snapshot);value['status']['status']='CANCEL_ACKNOWLEDGED'
        result=self.observe(lambda ref,timeout:value)
        self.assertEqual(result['provider_status'],'CANCEL_ACKNOWLEDGED')
        self.assertFalse(result['resource_release_verified'])

    def test_download_explicit_pages_keeps_bytes_and_brackets_source(self):
        api=Api(('next',''));queries=[]
        def query(ref):queries.append(ref);return self.f.snapshot
        result=download(api,self.f.submission,read(self.f.prepared/'notebook.ipynb'),
            self.root/'download-attempt',query=query)
        self.assertEqual([call[1]['page_token'] for call in api.calls],['','next'])
        self.assertEqual(len(result['files']),2);self.assertEqual(len(queries),2)
        self.assertFalse(result['resource_release_verified'])
        with self.assertRaises(FileExistsError):
            download(api,self.f.submission,read(self.f.prepared/'notebook.ipynb'),
                self.root/'download-attempt',query=query)
        self.assertEqual(len(api.calls),2)

    def test_download_repeated_cursor_preserves_partial_and_refuses_success(self):
        api=Api(('again','again'));destination=self.root/'download-attempt'
        with self.assertRaisesRegex(ValueError,'Repeated'):
            download(api,self.f.submission,read(self.f.prepared/'notebook.ipynb'),destination,
                query=lambda ref:self.f.snapshot)
        self.assertEqual(len(list((destination/'files').rglob('*.json'))),2)
        self.assertTrue((destination/'ERROR.json').exists());self.assertFalse((destination/'DOWNLOAD.json').exists())

    def test_changed_version_after_download_cannot_publish_success(self):
        changed=copy.deepcopy(self.f.snapshot);changed['after']['metadata']['currentVersionNumber']=2
        snapshots=iter((self.f.snapshot,changed));destination=self.root/'download-attempt'
        with self.assertRaisesRegex(ValueError,'changed'):
            download(Api(),self.f.submission,read(self.f.prepared/'notebook.ipynb'),destination,
                query=lambda ref:next(snapshots))
        self.assertTrue((destination/'ERROR.json').exists());self.assertFalse((destination/'DOWNLOAD.json').exists())

    def test_running_provider_does_not_download(self):
        value=copy.deepcopy(self.f.snapshot);value['status']['status']='RUNNING';api=Api()
        with self.assertRaisesRegex(ValueError,'not terminal'):
            download(api,self.f.submission,read(self.f.prepared/'notebook.ipynb'),self.root/'download-attempt',
                query=lambda ref:value)
        self.assertEqual(api.calls,[])

    def test_sdk_filter_includes_actual_root_archive_and_outer_phase_evidence(self):
        for name in ('RESULTS.tar','ARCHIVE.json','LEASE.json','setup/SUPERVISOR_INTENT.json',
                     'input-verification/CHILD_EXIT.json','archive-operation/CHILD.log'):
            self.assertIsNotNone(re.search(PATTERN,PREFIX+name),name)
        for name in (PREFIX+'child/result/state.pt','other-task/RESULTS.tar',PREFIX+'child/RESULTS.tar'):
            self.assertIsNone(re.search(PATTERN,name),name)


if __name__=='__main__':unittest.main()
