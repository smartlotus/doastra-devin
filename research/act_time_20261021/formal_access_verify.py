"""Real temporary files and two protocol participants; no OAuth, Drive or VM calls."""
import json
import hashlib
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path,PurePosixPath
from types import SimpleNamespace
from .formal_access import Worker,PROTOCOL,OWNER,SCOPES,credential,remote,service
from .formal_contract import digest,file_sha,read
from .formal_ledger import durable_new


class Files:
    def __init__(self,base,folder):self.base=base;self.folder=folder;self.uploads=[];self.fail_offer=False
    def path(self,path):
        p=PurePosixPath(path).relative_to(self.base)
        if '..' in p.parts:raise ValueError('Path escape')
        return self.folder.joinpath(*p.parts)
    def upload(self,source,path):
        self.uploads.append(path)
        if self.fail_offer and PurePosixPath(path).name.startswith('OFFER_'):
            raise TimeoutError('Synthetic unknown upload result')
        target=self.path(path);target.parent.mkdir(parents=True,exist_ok=True)
        # Write atomically so a reader cannot observe an incomplete synthetic transfer.
        pending=target.with_suffix('.pending');shutil.copyfile(source,pending);pending.replace(target)
    def download(self,path,target):shutil.copyfile(self.path(path),target)


class Protocol(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.cloud=self.root/'cloud';self.cloud.mkdir()
        self.base='/content/act-formal-synthetic';self.files=Files(self.base,self.cloud)
        self.identity=dict(protocol=PROTOCOL,scope_id='ACT-TIME-FORMAL36-001',owner_thread=OWNER,
            contract_sha256='1'*64,data_manifest_sha256='2'*64,model_manifest_sha256='3'*64,
            endpoint='SYNTHETIC_ENDPOINT',notebook_uuid='SYNTHETIC_UUID',namespace_parent_id='1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO')
        value=dict(access_token='SYNTHETIC_OLD',expires_at_epoch=time.time()+3600,scopes=sorted(SCOPES))
        self.initial=self.cloud/'private/initial.json';durable_new(self.initial,value)
        self.guard=self.root/'guard-access.json';shutil.copyfile(self.initial,self.guard)
        self.candidate=self.root/'exported.json';durable_new(self.candidate,dict(value,access_token='SYNTHETIC_NEW'))
        self.producers=0;self.probes=0;self.checked=0;self.probe_bytes={}
        outer=self
        class MappedWorker(Worker):
            def resolve_slot(self,path):return outer.files.path(path).resolve()
        self.worker=MappedWorker(self.cloud,self.identity,SimpleNamespace(path=self.initial),self.probe,
                                 required_seconds=120,wait_seconds=5)
        class Drive:
            def verify_bytes(_,file_id,sha,size,output):
                outer.checked+=1
                raw=outer.probe_bytes[file_id]
                if (sha,size)!=(hashlib.sha256(raw).hexdigest(),len(raw)):raise ValueError('Probe changed')
                output.write(raw)
                return size
        self.drive=Drive()
    def probe(self,rid):
        self.probes+=1
        raw=json.dumps(dict(self.identity,request_id=rid)).encode();self.probe_bytes['SYNTHETIC_PROBE']=raw
        return dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',parent_id=self.identity['namespace_parent_id'],
                    file_id='SYNTHETIC_PROBE',sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
    def producer(self,audit,minimum):
        self.producers+=1;durable_new(audit,dict(status='SYNTHETIC',minimum=minimum));return self.candidate
    def request(self):
        return dict(self.identity,request_id='001-'+digest('unit')[:16],unit='unit',previous_sha256=file_sha(self.initial),
                    required_validity_seconds=120,pending_objects=0,unit_open=False,
                    scientific_write_inflight=False,valid_until=time.time()+30)
    def serve(self,r):
        return service(r,identity=self.identity,base=self.base,private=self.root/'host',guard_access=self.guard,
                       contents=self.files,drive=self.drive,producer=self.producer,protect_fn=lambda p:None)
    def test_full_handshake_waits_for_worker_confirmation_and_deduplicates(self):
        result={}
        def work():
            try:result['value']=self.worker.boundary('unit')
            except BaseException as exc:result['error']=exc
        thread=threading.Thread(target=work);thread.start()
        try:
            end=time.monotonic()+5
            while not (self.cloud/'ACCESS_REQUEST.json').exists() and time.monotonic()<end:time.sleep(.01)
            r=read(self.cloud/'ACCESS_REQUEST.json');rid=r['request_id']
            self.assertFalse(self.serve(r)) # Offer only: no ACTIVE yet.
            while not (self.cloud/('ACTIVE_'+rid+'.json')).exists() and time.monotonic()<end:time.sleep(.01)
            self.assertFalse(self.serve(r)) # CONFIRM sent is not worker consumption.
            self.assertFalse((self.root/'host/access_exchange'/rid/'COMPLETE.json').exists())
            thread.join(5)
            if 'error' in result:raise result['error']
            self.assertIn('value',result)
            self.assertTrue(self.serve(r));uploads=len(self.files.uploads)
            self.assertTrue(self.serve(r));self.assertEqual(len(self.files.uploads),uploads)
            self.assertEqual((self.producers,self.probes,self.checked),(1,1,1))
            self.assertEqual(file_sha(self.guard),file_sha(self.candidate))
            self.assertTrue(self.initial.exists())
        finally:
            (self.cloud/'STOP').touch();thread.join(6)
    def test_same_request_does_not_repeat_producer_or_upload(self):
        r=self.request();self.assertFalse(self.serve(r));n=len(self.files.uploads)
        self.assertFalse(self.serve(r));self.assertEqual(self.producers,1);self.assertEqual(len(self.files.uploads),n)
    def test_changed_body_reusing_id_is_refused(self):
        r=self.request();self.serve(r)
        with self.assertRaisesRegex(ValueError,'reused'):self.serve(dict(r,unit='another'))
        self.assertEqual(self.producers,1)
    def test_ambiguous_offer_upload_is_never_replayed(self):
        self.files.fail_offer=True;r=self.request()
        with self.assertRaises(TimeoutError):self.serve(r)
        uploads=len(self.files.uploads)
        with self.assertRaisesRegex(RuntimeError,'no refresh/upload replay'):self.serve(r)
        self.assertEqual(self.producers,1);self.assertEqual(len(self.files.uploads),uploads)
    def test_pending_open_wrong_owner_and_expiry_stop_before_producer(self):
        for patch in (dict(pending_objects=1),dict(unit_open=True),dict(owner_thread='FOREIGN'),dict(valid_until=0)):
            with self.subTest(patch=patch),self.assertRaises(ValueError):self.serve(dict(self.request(),**patch))
        self.assertEqual(self.producers,0)
    def test_wrong_previous_slot_stops_before_refresh(self):
        with self.assertRaisesRegex(ValueError,'Previous'):self.serve(dict(self.request(),previous_sha256='0'*64))
        self.assertEqual(self.producers,0)
    def test_nonfinite_or_corrupt_access_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'bytes differ'):credential(self.initial,'0'*64,0)
        self.candidate.write_text('{"access_token":"SYNTHETIC","expires_at_epoch":NaN,"scopes":[]}')
        with self.assertRaisesRegex(ValueError,'Nonfinite'):credential(self.candidate,file_sha(self.candidate),0)
    def test_posix_remote_path_on_windows(self):
        self.assertEqual(remote(self.base,'private/access.json'),self.base+'/private/access.json')
        with self.assertRaises(ValueError):remote('/content/../escape','file')

    def test_atomic_envelope_refuses_overwrite(self):
        from .formal_access import publish_json
        path=self.root/'envelope.json';publish_json(path,{'original':True})
        with self.assertRaises(FileExistsError):publish_json(path,{'original':False})
        self.assertEqual(read(path),{'original':True})

    def test_active_probe_must_bind_same_request(self):
        r=self.request();self.serve(r);rid=r['request_id']
        offer=read(self.root/'host/access_exchange'/rid/'OFFER.json')
        probe=self.probe('FOREIGN_REQUEST')
        durable_new(self.cloud/('ACTIVE_'+rid+'.json'),dict(self.identity,request_id=rid,
                    sha256=offer['sha256'],path=offer['path'],provider_probe=probe))
        before=file_sha(self.guard)
        with self.assertRaisesRegex(ValueError,'Foreign/stale'):self.serve(r)
        self.assertEqual(file_sha(self.guard),before)

    def test_scientific_archive_excludes_private_transport_files(self):
        import tarfile
        from .formal_job import archive_evidence
        evidence=self.root/'evidence'
        durable_new(evidence/'RESULT.json',dict(status='SYNTHETIC'))
        durable_new(evidence/'private/LOCAL.json',dict(secret='SYNTHETIC'))
        target=self.root/'result.tar';archive_evidence(evidence,target)
        with tarfile.open(target) as tf:self.assertEqual(tf.getnames(),['RESULT.json'])


if __name__=='__main__':unittest.main()
