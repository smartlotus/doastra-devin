"""Fake credentials/local wire doubles; zero OAuth, provider, VM or model calls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
import uuid
from types import SimpleNamespace
from unittest.mock import patch
from . import renewal as r


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    actual=dict(OAuth_POSTs=0,provider_calls=0,VM_calls=0,model_calls=0,real_credential_files_read=0)
    with tempfile.TemporaryDirectory(prefix='pi0_fake_wire_') as tmp:
        root=Path(tmp);worker=root/'worker';worker.mkdir();(worker/'.private').mkdir()
        host=root/'host';host.mkdir();active=host/'active.json'
        old=dict(access_token='FAKE_ONLY_OLD',expires_at_epoch=time.time()+1000,scopes=sorted(r.SCOPES))
        raw=(json.dumps(old)+'\n').encode();(worker/'.private/access.json').write_bytes(raw);active.write_bytes(raw)
        from scripts.colab_maintenance_20261021.storage import pi0_access_export
        binding=dict(endpoint='fixture-no-real-endpoint',notebook_uuid=str(uuid.uuid4()),
                     science_contract_sha256='a'*64,producer_sha256=r.sha(pi0_access_export.__file__))
        remote='/content/fixture_pi0/package';binding['remote_private']=remote+'/.private'
        objects={};logical={'producer':0,'probe':0,'independent_readback':0}
        class Contents:
            def path(self,name):
                assert name.startswith(remote+'/');target=(worker/name[len(remote)+1:]).resolve();target.relative_to(worker.resolve());return target
            def upload(self,source,target):
                destination=self.path(target);assert destination.parent.is_dir();shutil.copyfile(source,destination)
            def download(self,source,target):shutil.copyfile(self.path(source),target)
        class Storage:
            def __init__(self):self.store=SimpleNamespace(api=SimpleNamespace(auth=SimpleNamespace(path=worker/'.private/access.json')))
            def commit(self,path,role):
                assert r.read(worker/'.private/access.json')['access_token']=='FAKE_ONLY_CANDIDATE'
                logical['probe']+=1;raw=Path(path).read_bytes();key='fixture-'+hashlib.sha256(raw).hexdigest();objects[key]=raw
                return dict(file_id=key,parent_id=r.PARENT,line='pi0',sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),
                            tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',fixture=True)
        class Drive:
            def verify_bytes(self,file_id,digest,size):
                logical['independent_readback']+=1;raw=objects[file_id]
                assert hashlib.sha256(raw).hexdigest()==digest and len(raw)==size;return len(raw)
        def fake_export(target,audit_path,minimum):
            logical['producer']+=1;target=Path(target);target.resolve().relative_to(root.resolve())
            target.parent.mkdir(parents=True,exist_ok=True)
            value=dict(access_token='FAKE_ONLY_CANDIDATE',expires_at_epoch=time.time()+4000,scopes=sorted(r.SCOPES))
            target.write_text(json.dumps(value));audit=dict(status='ACCESS_ONLY_EXPORTED_ACTUAL_PROVIDER_METADATA_PASS',
              target_bytes=target.stat().st_size,target_sha256=r.sha(target),provider_metadata_file_id=r.PARENT,fixture=True)
            r.write(audit_path,audit);return audit
        bridge=r.HostEvent(root,host/'events',active,remote,binding,Contents(),Drive(),lambda *a,**k:None)
        exchange=r.Exchange(bridge);out=[];errors=[]
        def task():
            try:out.append(r.worker_event(worker,binding,Storage(),'optimizer',minimum=3000))
            except BaseException as e:errors.append(type(e).__name__)
        with patch.object(pi0_access_export,'export',fake_export):
            thread=threading.Thread(target=task,daemon=True);thread.start();end=time.time()+12
            while thread.is_alive() and time.time()<end:
                exchange.tick();time.sleep(.03)
            thread.join(timeout=1)
            assert not thread.is_alive() and not errors and out==[True],(errors,out)
            assert active.read_bytes()==(worker/'.private/access.json').read_bytes()
            request_id=next(iter(exchange.events));request=exchange.events[request_id]['request']
            assert exchange.events[request_id]['stage']=='DONE'
            try:bridge.prepare(request)
            except (FileExistsError,ValueError):pass
            else:raise AssertionError('Same producer event replayed')
            assert logical=={'producer':1,'probe':1,'independent_readback':1}
        for edit in [dict(endpoint='foreign'),dict(force_refresh_required=True),dict(deadline_epoch=float('nan'))]:
            bad=dict(request,**edit)
            try:r.request_valid(bad,binding,time.time())
            except ValueError:pass
            else:raise AssertionError('Invalid event accepted')
        try:r.credential(dict(old,expires_at_epoch=float('nan')),120,time.time())
        except ValueError:pass
        else:raise AssertionError('Nonfinite expiry accepted')
    result=dict(status='SYNTHETIC_LOCAL_RENEWAL_WIRE_PASS_NOT_PROVIDER_QUALIFICATION',
        mock_scope='Producer, Contents and provider replies are explicit local doubles with fake tokens; no real grant or network',
        logical_fixture_calls=logical,actual_calls=actual,
        checks=['safe request to immutable candidate full readback','original same-slot client probe','controller active/probe verification',
                'worker CONFIRM and terminal before guard slot then READY','no repeated producer event','foreign/forced/nonfinite refusal'],
        source_sha256=r.sha(r.__file__))
    r.write(a.output,result);print(json.dumps(result))

if __name__=='__main__':main()
