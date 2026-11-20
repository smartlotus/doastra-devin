import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import batch_parallel_closeout as m
from . import batch_mode


class ParallelFactsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime')
        self.addCleanup(tmp.cleanup); self.root = Path(tmp.name)
        self.nb = self.root/'notebook.ipynb'; self.policy = self.root/'POLICY.json'
        self.source = dict(cells=[dict(cell_type='code', source=['x=1\n'])])
        self.nb.write_text(json.dumps(self.source)); self.policy.write_text(json.dumps(m.POLICY))
        self.sub = dict(kernel_id=123, version=1, ref='lotus30/test-batch')
        record = dict(metadata=dict(id=123,currentVersionNumber=1,ref='/code/lotus30/test-batch'),
                      blob=dict(source=json.dumps(self.source)))
        self.samples = [dict(before=copy.deepcopy(record), after=copy.deepcopy(record),
            status=dict(status='COMPLETE'),observed_utc=f'2026-10-26T06:1{n}:00+00:00',
            quota=dict(time_used=100+n*90,time_reserved=0,total_time_allowed=108000)) for n in range(2)]

    def run_audit(self): return m.audit(self.samples,self.sub,self.nb,self.policy)

    def test_growing_account_usage_retains_failure_and_never_grants_release(self):
        before=copy.deepcopy(self.samples)
        with self.assertRaises(ValueError):batch_mode.audit_evidence(self.samples,self.sub,self.nb)
        value=self.run_audit()
        self.assertFalse(value['release_verified']); self.assertEqual(value['quota_attribution'],'UNKNOWN')
        self.assertFalse(value['explicit_version_status_request']); self.assertEqual(before,self.samples)
        with self.assertRaises(ValueError):m.require_release(value)

    def test_explicit_version_still_not_resource_release(self):
        for sample in self.samples:sample['status_request']=dict(ref=self.sub['ref'],version_label='v1')
        value=self.run_audit();self.assertTrue(value['explicit_version_status_request'])
        self.assertEqual(value['session_identity'],'UNKNOWN');self.assertFalse(value['release_verified'])

    def test_reject_wrong_source_version_ref_request_and_nonterminal(self):
        original=copy.deepcopy(self.samples)
        changes=[lambda s:s['after']['metadata'].update(id=124),
                 lambda s:s['before']['metadata'].update(currentVersionNumber=2),
                 lambda s:s['after']['metadata'].update(ref='lotus30/other'),
                 lambda s:s['after']['blob'].update(source=json.dumps(dict(cells=[]))),
                 lambda s:s.update(status_request=dict(ref=self.sub['ref'],version_label='2')),
                 lambda s:s['status'].update(status='RUNNING'),
                 lambda s:s['status'].update(status='ERROR')]
        for change in changes:
            self.samples=copy.deepcopy(original);change(self.samples[1])
            with self.assertRaises(ValueError):self.run_audit()

    def test_corrupt_times_quota_policy_reject(self):
        original=copy.deepcopy(self.samples)
        for field,value in [('observed_utc','2026-10-26T06:10:01+00:00'),('observed_utc','2026-10-26T06:11:00')]:
            self.samples=copy.deepcopy(original);self.samples[1][field]=value
            with self.assertRaises(ValueError):self.run_audit()
        self.samples=copy.deepcopy(original);self.samples[1]['quota']['time_used']=float('nan')
        with self.assertRaises(ValueError):self.run_audit()
        self.samples=original;self.policy.write_text('{}')
        with self.assertRaises(ValueError):self.run_audit()

    def test_receipt_changes_and_false_release_reject_without_network(self):
        with patch.object(m,'version_snapshot',side_effect=AssertionError('network not allowed')):
            value=self.run_audit()
            self.assertEqual(m.validate_receipt(value,self.samples,self.sub,self.nb,self.policy),value)
            for key,val in [('release_verified',True),('session_identity',123),('samples_sha256','bad')]:
                changed=dict(value);changed[key]=val
                with self.assertRaises(ValueError):m.validate_receipt(changed,self.samples,self.sub,self.nb,self.policy)

    def test_persisted_log_proves_only_exact_task_termination(self):
        body=json.dumps([dict(stream_name='stdout',time=1.2,data='SECRET_NOT_ECHOED')]).encode()
        receipt=dict(request_method='GET',request_path='/v1/kernels/logs/stream/'+self.sub['ref'],
                     version_label='v1',http_status=200,content_type='application/json; charset=utf-8',
                     response_bytes=len(body),response_sha256=hashlib.sha256(body).hexdigest(),
                     observed_utc='2026-10-26T06:12:00+00:00')
        result=m.audit_persisted_log(receipt,body,self.sub)
        self.assertTrue(result['task_session_terminated']);self.assertFalse(result['release_verified'])
        self.assertNotIn('SECRET_NOT_ECHOED',json.dumps(result))
        for key,val in [('content_type','text/event-stream'),('http_status',206),('version_label','2'),('version_label','1'),
                        ('request_path','/v1/kernels/logs/stream/lotus30/other'),('response_sha256','bad')]:
            changed=dict(receipt);changed[key]=val
            with self.assertRaises(ValueError):m.audit_persisted_log(changed,body,self.sub)
        for bad in [b'[]',b'{}',b'[{"data":"x"}]',b'not JSON']:
            changed=dict(receipt,response_bytes=len(bad),response_sha256=hashlib.sha256(bad).hexdigest())
            with self.assertRaises(ValueError):m.audit_persisted_log(changed,bad,self.sub)

    def test_probe_brackets_one_get_and_refuses_live_or_changed_source(self):
        from types import SimpleNamespace
        from contextlib import nullcontext
        from . import session_termination_probe as probe
        body=json.dumps([dict(stream_name='stdout',time=1,data='private')]).encode()
        calls=[]
        class Response:
            status_code=200; headers={'Content-Type':'application/json'}
            def iter_content(self,chunk_size):yield body
        response=Response()
        def get(url,**kw):calls.append((url,kw));return nullcontext(response)
        http=SimpleNamespace(_endpoint='https://api.kaggle.com',_init_session=lambda:None,
             _session=SimpleNamespace(headers={},auth=object(),get=get,mount=lambda *args:None))
        api=SimpleNamespace(_kernel_version_label=lambda v:'v'+v,
                            build_kaggle_client=lambda:nullcontext(SimpleNamespace(_http_client=http)))
        dest=self.root/'probe';dest.mkdir();snap=copy.deepcopy(self.samples[0])
        result=probe.observe(api,lambda ref:snap,self.sub,self.nb,dest,{})
        self.assertTrue(result['source_bracket_verified']);self.assertEqual(len(calls),1)
        self.assertTrue(calls[0][1]['verify']);self.assertEqual(calls[0][1]['timeout'],(15,30))
        self.assertFalse(calls[0][1]['allow_redirects'])
        dest=self.root/'live';dest.mkdir();response.headers={'Content-Type':'text/event-stream'}
        with self.assertRaises(ValueError):probe.observe(api,lambda ref:snap,self.sub,self.nb,dest,{})
        self.assertFalse((dest/'RESPONSE.private.json').exists())
        dest=self.root/'changed';dest.mkdir();response.headers={'Content-Type':'application/json'}
        bad=copy.deepcopy(snap);bad['after']['metadata']['currentVersionNumber']=2
        sequence=iter([snap,bad])
        with self.assertRaises(ValueError):probe.observe(api,lambda ref:next(sequence),self.sub,self.nb,dest,{})
        self.assertFalse((dest/'RESULT.json').exists());self.assertTrue((dest/'AFTER.private.json').exists())

    def test_sdk_source_import_ignores_authenticated_api_attribute(self):
        import sys
        from types import ModuleType
        from .session_termination_probe import sdk_source_hashes
        package=ModuleType('kaggle');package.api=object()
        official=ModuleType('kaggle.api.kaggle_api_extended');official.__file__=str(self.nb)
        service=ModuleType('kagglesdk.kernels.services.kernels_api_service');service.__file__=str(self.policy)
        with patch.dict(sys.modules,{'kaggle':package,'kaggle.api.kaggle_api_extended':official,
                 'kagglesdk.kernels.services.kernels_api_service':service}):
            hashes=sdk_source_hashes()
        self.assertEqual(hashes[self.nb.name],hashlib.sha256(self.nb.read_bytes()).hexdigest())

    def test_sdk_snapshot_deadline_tls_version_and_no_retry(self):
        from types import SimpleNamespace
        from contextlib import nullcontext
        from . import session_termination_probe as probe
        calls=[];mounts=[];requests=[]
        def client():
            session=SimpleNamespace(send=lambda p,**kw:calls.append(kw),mount=lambda u,a:mounts.append(a.max_retries.total))
            http=SimpleNamespace(_init_session=lambda:None,_session=session)
            def invoke(request):
                requests.append(request);session.send(object(),timeout=999,verify=False)
                return SimpleNamespace(to_dict=lambda:{'fixture':True})
            return nullcontext(SimpleNamespace(http_client=lambda:http,
                kernels=SimpleNamespace(kernels_api_client=SimpleNamespace(get_kernel=invoke,get_kernel_session_status=invoke))))
        probe.sdk_snapshot(SimpleNamespace(build_kaggle_client=client,_kernel_version_label=lambda v:'v'+v),self.sub)
        self.assertEqual(len(calls),3);self.assertEqual(mounts,[0,0,0])
        self.assertEqual(requests[1].version_label,'v1')
        for kw in calls:self.assertEqual(kw,dict(timeout=(15,30),verify=True,allow_redirects=False))

    def test_safe_error_exposes_only_fixed_native_exit(self):
        from . import session_termination_probe as probe
        error=probe.safe_error(RuntimeError('secret URL token Native read transport exit 56 other secret'))
        self.assertEqual(error['native_transport_exit'],56)
        self.assertNotIn('secret',json.dumps(error))
        self.assertNotIn('native_transport_exit',probe.safe_error(ValueError('arbitrary exit 42')))
        error=RuntimeError('secret');error.response=type('Response',(),{'status_code':404})()
        self.assertEqual(probe.safe_error(error)['http_status'],404)
        self.assertNotIn('secret',json.dumps(probe.safe_error(error)))


if __name__=='__main__':unittest.main()
