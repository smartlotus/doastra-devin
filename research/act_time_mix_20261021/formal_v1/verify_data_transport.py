"""Tiny synthetic tar, actual localhost GETs and production MX shard consumer."""
import copy
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import io
import json
from pathlib import Path
import tarfile
import threading
import uuid
import requests
from .data_transport import restore as production_restore,verified_proof,SCHEMA,PINS
from .inputs import validate_delivery
from research.pusht_act_pool_20261021.portable_unit.manifest import digest


def restore(*args,**kwargs):
    # Tiny fixture only. Production retains its 1GiB default reserve.
    kwargs.setdefault('min_free_bytes',64*1024)
    return production_restore(*args,**kwargs)


def main():
    root=Path('reports/act_time_mix_20261021/local')/('parts_adapter_fixture_'+uuid.uuid4().hex);root.mkdir(parents=True)
    raw=io.BytesIO();payload=bytes(range(256))*200
    with tarfile.open(fileobj=raw,mode='w') as tf:
        m=tarfile.TarInfo('portable/data.bin');m.size=len(payload);tf.addfile(m,io.BytesIO(payload))
    archive=raw.getvalue();objects={};parts=[]
    sha=lambda b:hashlib.sha256(b).hexdigest()
    for i,start in enumerate(range(0,len(archive),8192),1):
        block=archive[start:start+8192];key='part-'+str(i);objects[key]=block
        parts.append(dict(index=i,offset=start,bytes=len(block),sha256=sha(block),file_id=key,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
    artifact=dict(format='tar',bytes=len(archive),sha256=sha(archive));descriptor=dict(transport_schema=SCHEMA,artifact=artifact,parts=parts)
    objects['descriptor']=json.dumps(descriptor,indent=2).encode()
    ref=dict(transport_schema=SCHEMA,artifact=artifact,parts=parts,descriptor=dict(file_id='descriptor',bytes=len(objects['descriptor']),sha256=sha(objects['descriptor']),tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
    calls=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            key=self.path.removeprefix('/');calls.append(key)
            if key not in objects:self.send_error(404);return
            block=objects[key];self.send_response(200);self.send_header('Content-Length',str(len(block)));self.end_headers();self.wfile.write(block)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever);thread.start()
    session=requests.Session();session.trust_env=False
    class Boundary:
        inflight=False
        count=0
        expired=True
        renewals=0
        fail_at=None
        def ensure(self):
            if self.inflight:raise ValueError('In-flight renewal forbidden')
            self.count+=1
            if self.fail_at==self.count:raise TimeoutError('Fixture closed-boundary expiry')
            if self.expired:self.renewals+=1;self.expired=False
    def api_factory(boundary):
        class API:
            def verify_bytes(self,key,expected,size,output):
                assert boundary.inflight
                h=hashlib.sha256();n=0
                with session.get(f'http://127.0.0.1:{server.server_port}/'+key,stream=True,timeout=2) as response:
                    response.raise_for_status()
                    for b in response.iter_content(1973):h.update(b);n+=len(b);output.write(b)
                if n!=size or h.hexdigest()!=expected:raise ValueError('Actual HTTP object bytes differ')
                return n
        return API
    def rejected(provider,label,*,boundary=None):
        boundary=boundary or Boundary();target=root/(label+'.tar')
        try:restore(provider,api_factory(boundary),boundary,target,root/(label+'-evidence'))
        except (ValueError,FileExistsError,TimeoutError):pass
        else:raise AssertionError('Bad transport accepted: '+label)
        assert not target.exists();return target,boundary
    try:
        boundary=Boundary();target=root/'good.tar';proof=restore(ref,api_factory(boundary),boundary,target,root/'good-evidence')
        assert target.read_bytes()==archive and calls[0]=='descriptor' and calls[1:]==[p['file_id'] for p in parts]
        assert boundary.count==len(parts)+1 and boundary.renewals==1
        verified_proof(ref,proof)
        with tarfile.open(target) as tf:assert tf.extractfile('portable/data.bin').read()==payload
        # Admission requires both the real transport proof and unchanged science identities.
        manifest=dict(contract_id='fixture-contract',data=dict(large_episode_ids=list(range(96)),small_episode_ids=list(range(24)),pool_contract_id='fixture-pool'),stats={})
        common=dict(manifest_sha256='a'*64,normalization_sha256=digest({}),pool_contract_id='fixture-pool',collection_contract_id='fixture-collection')
        admission=dict(common,status='PASS_FULL192_AUDIT_PORTABLE96_BASE24_STATS',registered=192,new_attempted=32,new_raw_audited=32,old_raw_audited=112)
        provider=dict(ref,**common,manifest_contract_id='fixture-contract',post_release_readback_receipt='fixture-independent')
        validate_delivery(admission,provider,manifest,'a'*64,transport_proof=proof)
        try:validate_delivery(admission,provider,manifest,'a'*64)
        except ValueError:pass
        else:raise AssertionError('Descriptor alone admitted')
        before=len(calls);wrong=copy.deepcopy(ref);wrong['parts'][0]['file_id']='not-the-described-part'
        rejected(wrong,'wrong-bound-list');assert calls[before:]==['descriptor']
        wrong=copy.deepcopy(ref);wrong['parts'].pop();before=len(calls);rejected(wrong,'missing-part');assert len(calls)==before
        wrong=copy.deepcopy(ref);wrong['parts'][0]['offset']=1;rejected(wrong,'wrong-order')
        rejected(dict(ref,file_id='descriptor',bytes=ref['descriptor']['bytes'],sha256=ref['descriptor']['sha256']),'descriptor-as-tar')
        wrong=copy.deepcopy(ref);wrong['descriptor']['sha256']='b'*64;before=len(calls);rejected(wrong,'bad-descriptor-sha');assert calls[before:]==['descriptor']
        original=objects['part-1'];objects['part-1']=b'X'*len(original)
        bad_target,b= rejected(ref,'corrupt-part');assert bad_target.with_name(bad_target.name+'.pending').exists()
        before=len(calls)
        try:restore(ref,api_factory(b),b,bad_target,root/'attempted-replay')
        except FileExistsError:pass
        else:raise AssertionError('Partial target replayed')
        assert len(calls)==before;objects['part-1']=original
        old_descriptor=objects['descriptor'];wrong=copy.deepcopy(ref);wrong['artifact']['sha256']='c'*64
        actual=dict(descriptor,artifact=wrong['artifact']);objects['descriptor']=json.dumps(actual).encode();wrong['descriptor'].update(bytes=len(objects['descriptor']),sha256=sha(objects['descriptor']))
        rejected(wrong,'wrong-whole-tar-sha');objects['descriptor']=old_descriptor
        b=Boundary();b.fail_at=2;rejected(ref,'expired-before-part',boundary=b);assert not b.inflight
        b=Boundary();b.inflight=True;before=len(calls);rejected(ref,'inflight',boundary=b);assert len(calls)==before
        before=len(calls)
        try:restore(ref,api_factory(Boundary()),Boundary(),root/'no-space.tar',root/'no-space-evidence',min_free_bytes=2**100)
        except ValueError:pass
        else:raise AssertionError('Insufficient storage accepted')
        assert len(calls)==before
        result=dict(status='MX_ORDERED_SHARD_CONSUMER_LOCAL_HTTP_PASS',parts=len(parts),actual_local_HTTP_GETs=len(calls),
                    verified_descriptor_before_parts=True,whole_tar_bytes=len(archive),whole_tar_sha256=sha(archive),
                    wrong_bound_descriptor_no_part_reads=True,pending_replay_no_reads=True,scientific_data=False,
                    real_credentials=0,Google_requests=0,VM=0,formal_updates=0,source_sha256=PINS,
                    counterexamples=['missing part','wrong order','descriptor as tar','bad descriptor SHA','corrupt part','wrong whole tar SHA','expiry before next part','inflight renewal','partial replay','insufficient storage before GET'])
        (root/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(result,fixture=str(root))))
    finally:session.close();server.shutdown();server.server_close();thread.join()


if __name__=='__main__':main()
