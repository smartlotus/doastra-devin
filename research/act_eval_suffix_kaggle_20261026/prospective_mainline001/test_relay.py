import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from .relay import WorkerRelay,replace,sha
from .runtime import validate,initial_reserve

ROOT=Path(__file__).resolve().parents[3]
COLD=ROOT/'.runtime/act_eval_suffix_20261024/single_chat_revision001/packet/cold'

class MemoryContents:
    def __init__(self,base,context):self.base=str(base);self.context=context;self.sequence=1;self.files={};self.sent={}
    def upload(self,source,path):
        key=(self.sequence,path);raw=Path(source).read_bytes()
        if key in self.files and self.files[key]!=raw:raise ValueError('Immutable bytes')
        self.files[key]=raw
    def download(self,path,target):
        key=(self.sequence,path)
        if key not in self.files:raise FileNotFoundError(path)
        replace(target,self.files[key])

class RelayTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'reports/act_eval_suffix_kaggle_20261026/prospective_mainline001/fixtures';base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.base=Path(self.temp.name);(self.base/'private').mkdir()
        self.context=dict(task_id='PUSHT-FORMAL-EVAL383-SUFFIX-20261024',endpoint='lotus30/fixture/version/1',notebook_uuid='11111111-1111-4111-8111-111111111111',source_packet_sha256='a'*64)
        self.contents=MemoryContents(self.base,self.context);self.relay=WorkerRelay(self.base,self.contents)
    def tearDown(self):self.temp.cleanup()
    def test_closed_only_and_stop(self):
        replace(self.base/'ACCESS_REQUEST.json',json.dumps(dict(self.context,request_id='boundary_1',complete_object_boundary=False,io_inflight=False,compute_inflight=False)).encode())
        with self.assertRaises(ValueError):self.relay.tick()
        (self.base/'STOP').touch();self.assertEqual(self.relay.tick(),'STOP');self.assertEqual(self.contents.files,{})
    def test_foreign_or_skipped_identity(self):
        for rid in ['boundary_2','001-abcdef']:
            replace(self.base/'ACCESS_REQUEST.json',json.dumps(dict(self.context,request_id=rid,complete_object_boundary=True,io_inflight=False,compute_inflight=False)).encode())
            with self.assertRaises(ValueError):self.relay.tick()
    def test_real_original_two_round_handshake(self):
        import sys
        sys.path.insert(0,str(COLD/'runtime_assets'))
        try:
            spec=importlib.util.spec_from_file_location('original_test_boundary',COLD/'runtime_assets/boundary.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        finally:sys.path.pop(0)
        active=self.base/'private/access.json';host_active=self.base/'host_access.json'
        value=dict(access_token='FIXTURE_ONLY',expires_at_epoch=time.time()+4000,scopes=sorted(m.SCOPES))
        replace(active,json.dumps(value).encode());replace(host_active,active.read_bytes())
        def producer(audit,**kwargs):
            self.assertEqual(kwargs['minimum'],3500)
            candidate=self.base/'candidate.json'
            replace(candidate,json.dumps(dict(value,access_token='FIXTURE_RENEWED',expires_at_epoch=time.time()+4000)).encode())
            return dict(status='MAINLINE_ACCESS_V2_READY',access_path=str(candidate),access_sha256=sha(candidate))
        host=m.HostBoundary(self.contents,str(self.base),self.base/'host',host_active,self.context,producer,lambda proof,candidate:None)
        worker=m.WorkerBoundary(self.base,self.context,lambda slot,rid:dict(request_id=rid),wait_seconds=10)
        for sequence in (1,2):
            if sequence==2:
                replace(active,json.dumps(dict(value,expires_at_epoch=time.time()+1199)).encode())
                replace(host_active,active.read_bytes())
            result=[];errors=[]
            def run():
                try:result.append(worker.ensure(force=sequence==1))
                except BaseException as e:errors.append(e)
            t=threading.Thread(target=run);t.start();end=time.monotonic()+8
            while t.is_alive() and time.monotonic()<end:
                self.relay.tick()
                try:host.tick()
                except FileNotFoundError:pass
                time.sleep(.01)
            t.join(1);self.assertFalse(t.is_alive());self.assertEqual(errors,[]);self.assertEqual(len(result),1)
            self.assertEqual(host.events['boundary_'+str(sequence)],'READY')
            self.assertTrue((self.base/f'SELECTED_boundary_{sequence}.json').exists())
        self.assertEqual(worker.sequence,2)
        self.assertEqual(json.loads(active.read_bytes())['access_token'],'FIXTURE_RENEWED')
    def test_initial_reserve_exact_boundary(self):
        p=self.base/'private/access.json'
        for expiry in (1199,1200):
            replace(p,json.dumps(dict(expires_at_epoch=expiry)).encode())
            with self.assertRaises(ValueError):initial_reserve(p,now=0)
        replace(p,json.dumps(dict(expires_at_epoch=1201)).encode());initial_reserve(p,now=0)
    def test_remote_stop(self):
        p=self.base/'stop_fixture.json';replace(p,json.dumps(dict(self.context,stop=True)).encode())
        self.contents.upload(p,str(self.base)+'/STOP')
        self.assertEqual(self.relay.tick(),'STOP');self.assertTrue((self.base/'STOP').exists())
    def test_deadline_scope_rejected(self):
        with self.assertRaises((ValueError,KeyError)):validate(dict(context=self.context,schema='acttime.prospective006.v1'))

if __name__=='__main__':unittest.main()
