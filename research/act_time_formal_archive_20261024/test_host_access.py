import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from research.act_time_20261021 import formal_access as protocol
from research.act_time_20261021.formal_contract import read,file_sha
from research.act_time_20261021.formal_ledger import durable_new
from .host_access import advance


class HandoffExchangeTests(unittest.TestCase):
    def test_real_service_drains_cold_confirmation_before_scientific_request(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp)/'cloud';private=Path(temp)/'host';base.mkdir();private.mkdir()
            slot=base/'private/access.json';guard=private/'guard.json'
            value=dict(access_token='fixture-initial',expires_at_epoch=time.time()+3500,scopes=sorted(protocol.SCOPES))
            durable_new(slot,value);shutil.copyfile(slot,guard)
            auth=SimpleNamespace(path=slot);calls=[];events=[];probes={}
            identity=dict(protocol=protocol.PROTOCOL,scope_id='ACT-TIME-FORMAL36-001',
                owner_thread=protocol.OWNER,contract_sha256='a'*64,data_manifest_sha256='b'*64,
                model_manifest_sha256='c'*64,endpoint='fixture',notebook_uuid='fixture',
                namespace_parent_id='1XDCGsy9P7yiXsJpkWCkG40AdZX9qRlKO')
            class Contents:
                def upload(self,source,target):Path(target).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
                def download(self,source,target):Path(target).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            class Drive:
                def verify_bytes(self,key,sha,count,output):output.write(probes[key]);return len(probes[key])
            def producer(audit,minimum):
                calls.append(1);target=private/('export'+str(len(calls))+'.json')
                durable_new(target,dict(value,access_token='fixture-'+str(len(calls))));return target
            def probe(rid):
                import hashlib
                raw=json.dumps(dict(identity,request_id=rid)).encode();probes[rid]=raw
                return dict(file_id=rid,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),
                    tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',parent_id=identity['namespace_parent_id'])
            def tick():
                latest=read(base/'ACCESS_REQUEST.json') if (base/'ACCESS_REQUEST.json').exists() else None
                r=advance(latest,private=private,identity=identity,base=str(base),guard_access=guard,
                    contents=Contents(),drive=Drive(),producer=producer,protect_fn=lambda p:None)
                events.append(r);return r
            def wait(worker,path,rid):
                for _ in range(5):
                    if path.exists():
                        result=read(path);protocol.verify_envelope(result,identity,rid);return result
                    tick()
                raise AssertionError('Exchange did not converge')
            with patch.object(protocol,'remote',side_effect=lambda b,n:str(Path(b)/n)),patch.object(protocol.Worker,'wait',wait):
                cold=protocol.Worker(base,identity,auth,probe,required_seconds=1200)
                first=cold.boundary('cold-credential-1')
                self.assertFalse((private/'access_exchange'/first['request_id']/'COMPLETE.json').exists())
                # The next worker immediately replaces ACCESS_REQUEST before host tail collection.
                scientific=protocol.Worker(base,identity,auth,probe,required_seconds=1200)
                second=scientific.boundary('qualification');tick()
            self.assertEqual(len(calls),2)
            self.assertNotEqual(first['request_id'],second['request_id'])
            self.assertEqual(file_sha(guard),file_sha(auth.path))
            self.assertTrue(any(e.get('drained_previous') and e['request_id']==first['request_id'] for e in events))
            for rid in (first['request_id'],second['request_id']):
                self.assertTrue((private/'access_exchange'/rid/'COMPLETE.json').exists())
            # Restarted host sees both closed exchanges and does not export again.
            tick();self.assertEqual(len(calls),2)
