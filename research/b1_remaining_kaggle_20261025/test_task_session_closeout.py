import copy
import json
from contextlib import nullcontext,ExitStack
from types import SimpleNamespace
from datetime import datetime,timezone
import unittest
from unittest.mock import patch

from . import task_session_closeout as m
from . import session_termination_probe as probe
from . import batch_mode
from .test_segment_collection import CollectionTests
from .segment_operation import commit_collected,resume_collected
from .segment_controller import load,request_stop
from research.pusht_formal_act_20261024.portable_unit.manifest import read,sha,atomic


class TaskSessionTests(unittest.TestCase):
    def setUp(self):
        f=CollectionTests('test_real_archive_exports_next_mount_without_advancing_controller')
        f.setUp();self.addCleanup(f.doCleanups);self.f=f
        f.observe();f.collect();batch_mode.bind(f.root);m.bind_revision(f.root)
        self.sub=read(f.lifecycle/'SUBMISSION.json');self.probe=f.root/'probe';self.probe.mkdir()
        atomic(self.probe/'INTENT.json',dict(ref=self.sub['ref'],version=1,
             submission_sha256=sha(f.lifecycle/'SUBMISSION.json'),notebook_sha256=sha(f.prepared/'notebook.ipynb'),
             wall_seconds=60,automatic_retry=False,transport='sdk'))
        source=copy.deepcopy(f.snapshot);source['metadata']['ref']=self.sub['ref']
        snapshot=dict(before=source,after=source,status=dict(status='COMPLETE'))
        body=json.dumps([dict(stream_name='stdout',time=1,data='fixture')]).encode()
        response=SimpleNamespace(status_code=200,headers={'Content-Type':'application/json'},
                                 iter_content=lambda **kw:iter([body]))
        http=SimpleNamespace(_endpoint='https://api.kaggle.com',_init_session=lambda:None,
             _session=SimpleNamespace(headers={},auth=object(),get=lambda *a,**kw:nullcontext(response),mount=lambda *a:None))
        api=SimpleNamespace(_kernel_version_label=lambda v:'v'+v,
             build_kaggle_client=lambda:nullcontext(SimpleNamespace(_http_client=http)))
        probe.observe(api,lambda ref:snapshot,self.sub,f.prepared/'notebook.ipynb',self.probe,m.SDK_HASHES)
        self.release=f.root/'TASK_RELEASE.json'
        atomic(self.release,self.certificate())

    def certificate(self):
        f=self.f
        return m.closeout(f.root,f.prepared,f.lifecycle,f.root/'accepted',self.probe)

    def commit(self):
        f=self.f
        return commit_collected(f.controller,f.prepared,f.lifecycle,f.root/'accepted',self.release,
                                contract=f.fx.contract,prefix=f.fx.prefix)

    def test_real_full_archive_commit_once_preserves_unknown_account(self):
        value=read(self.release);self.assertTrue(value['task_session_terminated'])
        self.assertEqual(value['account_resource_release'],'UNKNOWN')
        self.assertFalse(value['legacy_account_quota_gate_passed'])
        before=load(self.f.controller);state=self.commit();self.assertEqual(state['next_index'],1)
        self.assertEqual(self.commit(),state);self.assertEqual(before['budget'],state['budget'])
        self.assertEqual(len(state['provider_operations']),1)

    def test_sse_wrong_source_or_corrupt_raw_cannot_admit(self):
        path=self.probe/'LOG_TRANSPORT.json';original=path.read_bytes();value=read(path)
        value['content_type']='text/event-stream';path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):self.commit()
        path.write_bytes(original)
        path=self.probe/'AFTER.private.json';original=path.read_bytes();value=read(path)
        value['after']['metadata']['currentVersionNumber']=2;path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):self.commit()
        path.write_bytes(original)
        with (self.probe/'RESPONSE.private.json').open('ab') as f:f.write(b'bad')
        with self.assertRaises(ValueError):self.commit()
        self.assertEqual(load(self.f.controller)['next_index'],0)

    def test_user_stop_prevents_advancement_and_is_not_removed(self):
        f=self.f;request_stop(f.controller);stop=f.root/'STOP';stop.write_text('user')
        with self.assertRaises(ValueError):self.commit()
        error=f.root/'UNIT_ERROR.json';atomic(error,dict(submission=self.sub,automatic_replay=False))
        with patch('psutil.pid_exists',return_value=False):
            with self.assertRaisesRegex(ValueError,'User STOP'):
                resume_collected(f.controller,f.prepared,f.lifecycle,f.root/'accepted',self.release,
                  contract=f.fx.contract,prefix=f.fx.prefix,expected_controller_sha256=sha(f.controller),
                  host_error=error,old_owner_pids=[987654])
        self.assertEqual(stop.read_text(),'user');self.assertEqual(load(f.controller)['next_index'],0)

    def test_host_failure_recovery_uses_new_receipt_without_second_send(self):
        f=self.f;request_stop(f.controller);before=load(f.controller)
        error=f.root/'UNIT_ERROR.json';atomic(error,dict(submission=self.sub,automatic_replay=False))
        atomic(f.root/'MANUAL_CANCEL_REQUIRED.json',dict(submission=self.sub,reason='HOST_SUPERVISION_ERROR'))
        with patch('psutil.pid_exists',return_value=False):
            state=resume_collected(f.controller,f.prepared,f.lifecycle,f.root/'accepted',self.release,
                 contract=f.fx.contract,prefix=f.fx.prefix,expected_controller_sha256=sha(f.controller),
                 host_error=error,old_owner_pids=[987654])
        self.assertEqual(state['next_index'],1);self.assertEqual(state['budget'],before['budget'])
        self.assertEqual(len(state['provider_operations']),1);self.assertEqual(self.commit(),state)

    def test_revision_or_archive_changes_refuse(self):
        path=self.f.root/m.REVISION;original=path.read_bytes();value=read(path)
        value['provider_seconds']=9999;path.write_text(json.dumps(value))
        with self.assertRaises(ValueError):self.commit()
        path.write_bytes(original)
        with (self.f.download/'RESULTS.tar').open('ab') as f:f.write(b'bad')
        with self.assertRaises(ValueError):self.commit()

    def test_independent_after_retains_failed_probe_without_second_get(self):
        from . import session_termination_after as after
        f=self.f;snapshot=read(self.probe/'AFTER.private.json')
        (self.probe/'AFTER.private.json').unlink();(self.probe/'RESULT.json').unlink()
        atomic(self.probe/'ERROR.json',dict(error_type='ConnectionError',phase='AFTER_SNAPSHOT',native_transport_exit=56))
        error_bytes=(self.probe/'ERROR.json').read_bytes();body=(self.probe/'RESPONSE.private.json').read_bytes()
        dest=self.probe/'after001';dest.mkdir()
        atomic(dest/'INTENT.json',dict(schema='b1.independent-after-intent.v1',
             observed_utc=datetime.now(timezone.utc).isoformat(),ref=self.sub['ref'],version=1,
             submission_sha256=sha(f.lifecycle/'SUBMISSION.json'),notebook_sha256=sha(f.prepared/'notebook.ipynb'),
             originals=after.originals(self.probe),original_probe=str(self.probe),wall_seconds=60,
             automatic_retry=False,transport='native',tool_sha256=sha(after.__file__)))
        calls=[]
        after.observe(lambda ref:calls.append(ref) or snapshot,self.sub,f.prepared/'notebook.ipynb',self.probe,dest)
        value=m.closeout(f.root,f.prepared,f.lifecycle,f.root/'accepted',dest)
        self.assertEqual(value['probe']['completion_mode'],'INDEPENDENT_AFTER_ORIGINAL_FAILURE_RETAINED')
        self.assertEqual(calls,[self.sub['ref']]);self.assertEqual((self.probe/'ERROR.json').read_bytes(),error_bytes)
        self.assertEqual((self.probe/'RESPONSE.private.json').read_bytes(),body)
        self.assertFalse((self.probe/'RESULT.json').exists())
        atomic(self.release,value,replace=True);self.assertEqual(self.commit()['next_index'],1)
        changed=read(dest/'INTENT.json');changed['observed_utc']='2020-01-01T00:00:00+00:00'
        atomic(dest/'INTENT.json',changed,replace=True)
        with self.assertRaises(ValueError):self.commit()

    def test_campaign_new_branch_orders_probe_collection_then_commit(self):
        from . import campaign as c
        from .segment_schedule import build
        root=self.f.root/'flow';root.mkdir();atomic(root/m.REVISION,{'fixture':True})
        unit=build(read(c.CONTRACT),read(c.PREFIX_RECEIPT))['units'][0];events=[]
        def prepare(unit_id,path,**kw):
            path.mkdir();atomic(path/'BINDING.json',dict(notebook_sha256='a'*64,runtime_revision_sha256='b'*64))
        def save(controller,prepared,lifecycle,send,**kw):
            events.append('save');atomic(lifecycle/'SUBMISSION.json',self.sub)
        def bridge(module,*args,**kw):
            if module.endswith('session_termination_probe'):events.append('probe');self.assertEqual(kw['timeout'],80)
            return '{}'
        def collect(prepared,lifecycle,download,export,controller,**kw):
            events.append('collect');atomic(export/'B1_PREDECESSOR_ACCEPTANCE.json',dict(capsule_sha256='fixture'))
        with ExitStack() as stack:
            for name,value in [('prepare',prepare),('save_next_once',save),('_venv',bridge),
                ('observe_task_session',lambda *a:events.append('record')),
                ('download_outputs',lambda *a:events.append('download')),('collect_local',collect),
                ('commit_collected',lambda *a,**kw:events.append('commit'))]:stack.enter_context(patch.object(c,name,side_effect=value))
            stack.enter_context(patch.object(c,'stopping',return_value=False))
            stack.enter_context(patch.object(c,'quota_snapshot',return_value=dict(total=2400,used=0,reserved=0,free=2400)))
            stack.enter_context(patch.object(c,'lifecycle_create'))
            stack.enter_context(patch.object(batch_mode,'bind'))
            stack.enter_context(patch.object(batch_mode,'supervise',return_value='COMPLETE'))
            stack.enter_context(patch.object(m,'validate_revision',return_value='fixture'))
            stack.enter_context(patch.object(m,'closeout',side_effect=lambda *a:events.append('closeout') or {'fixture':True}))
            result=c.run_unit(root,unit,0,None,None,batch=True)
        self.assertEqual(events,['save','probe','record','download','collect','closeout','commit'])
        self.assertEqual(result['status'],'UNIT_COMMITTED')


if __name__=='__main__':unittest.main()
