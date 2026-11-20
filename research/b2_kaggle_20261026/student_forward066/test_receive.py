"""Independent receiver fixtures; explicitly synthetic, never scientific evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import worker as w
import receive

class Tests(unittest.TestCase):
    def fixture(self,base,n=114,pending=0):
        base=Path(base);run=base/'run';run.mkdir();scope=base/'scope.json';q=w.plan()
        s=dict(synthetic_fixture=True,plan_sha256=w.PLAN_HASH,sources={},identity=q['identity'],input_member_sha256={},environment=dict(platform='linux',python=[3,13],versions=w.PACKAGES,cuda='12.8',device_name='Tesla T4'))
        w.write(scope,s);h=w.adapter.sha(scope)
        resource=dict(scope_sha256=h,authorized=True,device='cuda')
        w.write(run/'RESOURCE_RECEIPT.json',resource)
        w.write(run/'INTENT.json',dict(scope_sha256=h,deadline_monotonic=123,resource_receipt_sha256=w.adapter.sha(run/'RESOURCE_RECEIPT.json'),caller_authorization_claim=resource))
        w.write(run/'PROCESS.json',dict(scope_sha256=h,pid=7))
        w.write(run/'CHILD_CLAIM.json',dict(scope_sha256=h,pid=7,deadline_monotonic=123))
        w.write(run/'SUPERVISOR.json',dict(scope_sha256=h,reason='EXITED' if n==114 else 'STOP',returncode=0 if n==114 else -1,elapsed_seconds=2))
        rows=[]
        for i,r in enumerate(q['requests'][:n+pending]):
            w.write(run/f'QUERY_{i:03d}_INTENT.json',dict(index=i,sample_id=r['sample_id'],sample_sha256=r['sample_sha256'],reserved_queries=1,reserved_chunks=1))
            if i<n:
                row=dict(index=i,sample_id=r['sample_id'],sample_sha256=r['sample_sha256'],raw_action=[0,0,0,-1],confirmed_chunks=1)
                rows.append(row);w.write(run/f'QUERY_{i:03d}_RESULT.json',row)
        if n==114:
            w.write(run/'PREDICTIONS.json',dict(plan_sha256=w.PLAN_HASH,identity=q['identity'],semantics='reset_immediate_raw_action_v1',rows=rows))
            w.write(run/'ENVIRONMENT.json',dict(platform='linux',python=[3,13],versions=w.PACKAGES,cuda='12.8',device='Tesla T4'))
            w.write(run/'MODEL_EXECUTION_RECEIPT.json',dict(status='COMPLETE_ACTUAL_FORWARD',scope_sha256=h,plan_sha256=w.PLAN_HASH,identity=q['identity'],prediction_sha256=w.adapter.sha(run/'PREDICTIONS.json'),environment_sha256=w.adapter.sha(run/'ENVIRONMENT.json'),sources={},input_member_sha256={},confirmed_queries=114,confirmed_chunks=114,optimizer_updates=0,native_calls=0,teacher_queries=0,pid=7))
        return scope,run
    def change(self,path,**values):
        v=json.loads(path.read_bytes());v.update(values);path.write_text(json.dumps(v),encoding='utf8')
    def test_valid_complete_is_explicitly_synthetic(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            s,r=self.fixture(tmp);v=receive.receive(s,r)
            self.assertEqual(v['status'],'COMPLETE_WORKER_RECEIPT_VALIDATED');self.assertFalse(v['scientific_evidence'])
    def test_stopped_prefix(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            s,r=self.fixture(tmp,2,1);v=receive.receive(s,r)
            self.assertEqual((v['reserved_queries'],v['confirmed_queries']),(3,2));self.assertFalse(v['scientific_evidence'])
    def test_complete_bad_scope_device_pid(self):
        for filename,values in [('SUPERVISOR.json',dict(scope_sha256='wrong')),('PROCESS.json',dict(pid=99)),('CHILD_CLAIM.json',dict(scope_sha256='wrong')),('ENVIRONMENT.json',dict(device='CPU')),('MODEL_EXECUTION_RECEIPT.json',dict(pid=99))]:
            with self.subTest(filename=filename),tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
                s,r=self.fixture(tmp);self.change(r/filename,**values)
                with self.assertRaises(ValueError):receive.receive(s,r)
    def test_bad_partial(self):
        for mode in ('gap','multiple_pending','nan','negative_elapsed','nan_elapsed','resource_scope'):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
                s,r=self.fixture(tmp,2,2 if mode=='multiple_pending' else 1)
                if mode=='gap': (r/'QUERY_001_RESULT.json').rename(r/'QUERY_009_RESULT.json')
                if mode=='nan':self.change(r/'QUERY_001_RESULT.json',raw_action=[0,0,0,float('nan')])
                if mode=='negative_elapsed':self.change(r/'SUPERVISOR.json',elapsed_seconds=-1)
                if mode=='nan_elapsed':self.change(r/'SUPERVISOR.json',elapsed_seconds=float('nan'))
                if mode=='resource_scope':self.change(r/'RESOURCE_RECEIPT.json',scope_sha256='wrong')
                with self.assertRaises(ValueError):receive.receive(s,r)

if __name__=='__main__':unittest.main()
