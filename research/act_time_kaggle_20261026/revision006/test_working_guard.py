"""Original service updates mutable host work slot; synthetic token expiry only."""
import hashlib
import json
import time
import unittest
import uuid
from unittest.mock import patch
from research.act_time_20261021.formal_access import service,PROTOCOL,OWNER,SCOPES
from research.act_time_20261021.formal_access_verify import Files
from research.act_time_20261021.formal_contract import read,file_sha,digest
from research.act_time_20261021.formal_ledger import durable_new
from research.act_time_kaggle_20261026.revision005.windows_store_bridge import ROOT,windows_transport
from research.act_time_kaggle_20261026.revision006.host import working_guard


class WorkGuardTests(unittest.TestCase):
    def test_original_service_rotates_work_slot_initial_bytes_remain(self):
        root=ROOT/'reports/act_time_kaggle_20261026/revision006/guard_tests'/uuid.uuid4().hex
        root.mkdir(parents=True);cloud=root/'cloud';cloud.mkdir();private=root/'private';private.mkdir()
        now=time.time();original=root/'BOOTSTRAP.json'
        durable_new(original,dict(access_token='SYNTHETIC_OLD',expires_at_epoch=now+1000,scopes=sorted(SCOPES)))
        original_sha=file_sha(original);guard=working_guard(original,private)
        tr=windows_transport();auth=tr.ShortAuth(guard)
        self.assertEqual(auth.bearer()[0],'SYNTHETIC_OLD')
        candidate=root/'SYNTHETIC_EXPORT.json'
        durable_new(candidate,dict(access_token='SYNTHETIC_NEW',expires_at_epoch=now+5000,scopes=sorted(SCOPES)))
        identity=dict(protocol=PROTOCOL,scope_id='ACT-TIME-FORMAL36-001',owner_thread=OWNER,
            contract_sha256='1'*64,data_manifest_sha256='2'*64,model_manifest_sha256='3'*64,
            endpoint='SYNTHETIC',notebook_uuid='SYNTHETIC',namespace_parent_id='1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO')
        base='/content/synthetic006';files=Files(base,cloud);rid='001-'+digest('unit')[:16]
        request=dict(identity,request_id=rid,unit='unit',previous_sha256=original_sha,
            required_validity_seconds=120,pending_objects=0,unit_open=False,
            scientific_write_inflight=False,valid_until=now+180)
        raw=json.dumps(dict(identity,request_id=rid)).encode()
        class Drive:
            def verify_bytes(self,file_id,sha,size,output):
                assert hashlib.sha256(raw).hexdigest()==sha and len(raw)==size
                output.write(raw);return size
        exports=[]
        def producer(audit,minimum):exports.append(minimum);return candidate
        def invoke():return service(request,identity=identity,base=base,private=private,guard_access=guard,
            contents=files,drive=Drive(),producer=producer,protect_fn=lambda p:None)
        self.assertFalse(invoke());offer=read(private/'access_exchange'/rid/'OFFER.json')
        durable_new(cloud/('ACTIVE_'+rid+'.json'),dict(identity,request_id=rid,sha256=offer['sha256'],path=offer['path'],
            provider_probe=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',parent_id=identity['namespace_parent_id'],
                file_id='SYNTHETIC_PROBE',sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))))
        self.assertFalse(invoke())
        with patch.object(tr.time,'time',return_value=now+1100):
            with self.assertRaises(tr.TransportError):tr.ShortAuth(original).bearer()
            self.assertEqual(auth.bearer()[0],'SYNTHETIC_NEW')
        self.assertEqual(file_sha(original),original_sha)
        self.assertEqual(file_sha(guard),file_sha(candidate));self.assertEqual(len(exports),1)


if __name__=='__main__':unittest.main()
