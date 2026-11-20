"""Production host path with real files and synthetic external resource boundaries."""
import io
import json
import shutil
import tarfile
import tempfile
from pathlib import Path,PurePosixPath
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from .formal_contract import file_sha,units
from .formal_ledger import durable_new
from .formal_host import shared,Plan,TASK,OWNER
from .formal_execute import execute
from .formal_bootstrap import extract,check_config


class HostPath(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.run=self.root/'run';self.run.mkdir()
        self.private=self.root/'private';self.private.mkdir();self.remote=self.root/'remote';self.remote.mkdir()
        self.contract=dict(development_roots=list(range(2036307000,2036307006)))
        self.identity=dict(task_id=TASK,owner_thread=OWNER,endpoint='SYNTHETIC',notebook_uuid='SYNTHETIC_UUID',contract_sha256='a'*64)
        self.inputs=dict(contract_sha256='a'*64,data_manifest_sha256='b'*64,model_manifest_sha256='c'*64,cloud_config={},bootstrap={})
        self.b=dict(project_root=str(self.root),run_dir=str(self.run),private_dir=str(self.private),access_path=str(self.private/'access.json'),
                    alias='SYNTHETIC',policy_mode='NO_USER_TIME_OR_CU_CAPS_PARALLEL_MINIMAL_LOOPS')
        durable_new(self.b['access_path'],dict(access_token='SYNTHETIC'))
        for name in ('bootstrap.py','launcher.py','drive_transport.py','NAMESPACE.json'):
            p=self.root/name;p.write_text('{}' if name.endswith('.json') else '# SYNTHETIC FILE\n')
            self.inputs['bootstrap'][name]=dict(path=str(p),sha256=file_sha(p))
        artifact=self.root/'artifact.tar'
        with tarfile.open(artifact,'x') as tf:
            raw=b'SYNTHETIC_NO_MODEL_OR_NATIVE';m=tarfile.TarInfo('evidence.txt');m.size=len(raw);tf.addfile(m,io.BytesIO(raw))
        self.artifact=artifact;self.sha=file_sha(artifact);self.uploads=[];self.dispatches=0;self.stops=0;self.closed=[]
        self.corrupt=None;self.dispatch_timeout=False;self.stop_after_dispatch=False;self.worker_failure=False
        outer=self
        class Contents:
            def file(_,name):
                p=PurePosixPath(name);assert p.parts[1]=='content'
                return outer.remote.joinpath(*p.parts[2:])
            def upload(_,src,dest):
                p=_.file(dest);p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,p);outer.uploads.append(dest)
                if outer.corrupt and p.name==outer.corrupt:p.write_text('CORRUPT_SYNTHETIC')
            def download(_,src,dest):shutil.copyfile(_.file(src),dest)
        self.client=Contents()
        class Runtime:
            def execute_code(_,code,timeout):
                if 'subprocess.Popen' in code:
                    outer.dispatches+=1
                    base=outer.remote/'act_formal36_SYNTHETIC_UUID'
                    rows=[dict(u,status='FAILURE') for u in units(outer.contract)]
                    audit=dict(denominator=36,independent_sample_size=6,rows=rows,scientific_complete=True,
                        counts=dict(SUCCESS=0,FAILURE=36,INVALID_INITIAL=0,UNKNOWN_OPEN_NO_REPLAY=0,NOT_RUN=0))
                    final=dict(outer.identity,status='FORMAL36_COMPLETE' if not outer.worker_failure else 'TECHNICAL_FAILURE',
                        actual_optimizer_updates=0,audit=audit,qualification=dict(status='FORMAL_NATIVE_CALLER_PREFIX_PASS'),
                        artifact=dict(file_id='SYNTHETIC_OBJECT',sha256=outer.sha,bytes=outer.artifact.stat().st_size,
                                      tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
                    durable_new(base/'HOST_FINAL.json',final)
                    durable_new(base/'HOST_JOB_EXIT.json',dict(outer.identity,exit_code=2 if outer.worker_failure else 0,stdout_closed=True))
                    if outer.stop_after_dispatch:(outer.run/'STOP').touch()
                    if outer.dispatch_timeout:raise TimeoutError('Synthetic response lost after actual dispatch')
                return []
            def stop(_):outer.stops+=1
        class Drive:
            def verify_bytes(_,fid,sha,count,out):
                assert fid=='SYNTHETIC_OBJECT' and sha==outer.sha
                out.write(outer.artifact.read_bytes());return outer.artifact.stat().st_size
        self.adapters=SimpleNamespace(live=False,setup=lambda private:None,client=None,drive=Drive(),
            store=SimpleNamespace(get=lambda alias:SimpleNamespace(endpoint='SYNTHETIC')),
            contents=lambda s:self.client,runtime=lambda s:Runtime(),wait=lambda seconds:None)
    def acquire(self,*args):return dict(endpoint='SYNTHETIC',notebook_uuid='SYNTHETIC_UUID')
    def run_host(self):
        shared();import host_runner
        plan=Plan(lambda *args:execute(*args,acquire_fn=self.acquire))
        plan.validate=lambda *args,**kwargs:(self.b,self.inputs,self.contract)
        plan.guard_identity=lambda run:dict(pid=0,creation_epoch=0)
        plan.private_error=lambda folder,label,error:dict(error_type=type(error).__name__)
        def closeout(*args):
            self.closed.append(True);return dict(status='RELEASE_CONFIRMED',endpoint='SYNTHETIC')
        with patch.object(host_runner,'closeout',closeout):
            return host_runner.run(plan,'SYNTHETIC_BINDING','SYNTHETIC_TICKET',adapters=self.adapters)
    def test_real_host_io_save_then_shared_release(self):
        self.assertEqual(self.run_host(),0)
        self.assertTrue((self.run/'FORMAL_ACCEPTANCE.json').exists())
        self.assertEqual((self.private/'FORMAL_ARTIFACT.tar').read_bytes(),self.artifact.read_bytes())
        self.assertEqual((self.dispatches,self.stops,len(self.closed)),(1,1,1))
        self.assertTrue((self.run/'FINAL_ACCEPTANCE.json').exists())
    def test_wrong_bootstrap_readback_prevents_dispatch_but_releases(self):
        self.corrupt='bootstrap.py';self.assertEqual(self.run_host(),2)
        self.assertEqual(self.dispatches,0);self.assertEqual(len(self.closed),1)
    def test_wrong_final_config_readback_prevents_dispatch_but_releases(self):
        self.corrupt='BOOT_CONFIG.json';self.assertEqual(self.run_host(),2)
        self.assertEqual(self.dispatches,0);self.assertEqual(len(self.closed),1)
    def test_dispatch_response_unknown_observes_without_reexecution(self):
        self.dispatch_timeout=True;self.assertEqual(self.run_host(),0)
        self.assertEqual(self.dispatches,1);self.assertTrue((self.run/'DISPATCH_OUTCOME_UNKNOWN.json').exists())
    def test_stop_propagates_once_after_dispatch_and_release(self):
        self.stop_after_dispatch=True;self.assertEqual(self.run_host(),0)
        self.assertEqual(sum(p.endswith('/STOP') for p in self.uploads),1)
        self.assertEqual(len(self.closed),1)
    def test_child_failure_still_reads_full_artifact_and_releases(self):
        self.worker_failure=True;self.assertEqual(self.run_host(),2)
        self.assertTrue((self.run/'ARTIFACT_READBACK.json').exists())
        self.assertFalse((self.run/'FINAL_ACCEPTANCE.json').exists());self.assertEqual(len(self.closed),1)
    def test_unbound_bootstrap_refused_before_network(self):
        with self.assertRaises(ValueError):check_config(dict(status='UNBOUND'))
    def test_archive_real_extraction_and_escape_refusal(self):
        target=self.root/'unpacked';extract(self.artifact,target,1024)
        self.assertEqual((target/'evidence.txt').read_bytes(),b'SYNTHETIC_NO_MODEL_OR_NATIVE')
        bad=self.root/'bad.tar'
        with tarfile.open(bad,'x') as tf:
            m=tarfile.TarInfo('../escape');m.size=1;tf.addfile(m,io.BytesIO(b'x'))
        with self.assertRaises(ValueError):extract(bad,self.root/'bad_extract',1024)
        self.assertFalse((self.root/'escape').exists())

    def test_actual_descriptor_is_read_before_restoring_ordered_transport(self):
        import hashlib
        from .formal_data_transport import restore
        raw=b'SYNTHETIC_TAR_BYTES';part=dict(index=1,offset=0,file_id='PART',bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')
        descriptor=dict(transport_schema='doastra.ordered-tar-shards.v1',artifact=dict(format='tar',bytes=len(raw),
            sha256=part['sha256']),parts=[part]);body=json.dumps(descriptor).encode()
        ref=dict(descriptor,descriptor=dict(file_id='DESC',bytes=len(body),sha256=hashlib.sha256(body).hexdigest()))
        calls=[]
        class API:
            def verify_bytes(_,fid,sha,size,out):
                calls.append(fid);value=body if fid=='DESC' else raw
                if len(value)!=size or hashlib.sha256(value).hexdigest()!=sha:raise ValueError('Bytes differ')
                out.write(value);return len(value)
        boundary=SimpleNamespace(ensure=lambda:None,inflight=False)
        target=self.root/'reassembled.tar';receipt=restore(ref,API,boundary,target)
        self.assertEqual(calls,['DESC','PART']);self.assertEqual(target.read_bytes(),raw)
        self.assertEqual(receipt['sha256'],part['sha256'])
        wrong=dict(ref,parts=[dict(part,file_id='FOREIGN')]);calls.clear()
        with self.assertRaisesRegex(ValueError,'descriptor and provider'):restore(wrong,API,boundary,self.root/'bad_result.tar')
        self.assertEqual(calls,['DESC']);self.assertFalse((self.root/'bad_result.tar').exists())

if __name__=='__main__':unittest.main()
