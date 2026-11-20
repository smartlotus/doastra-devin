"""Actual localhost Contents HTTP/Windows ACL, fake credentials/provider only."""
import base64
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from urllib.parse import unquote,urlsplit
import uuid
from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha
from .access_host import Exchange,PRODUCER_SHA,CANONICAL
from .access_worker import BoundaryAccess
from .private_acl import exact,ROOT,FIXTURES
from .verify import reject


def main():
    fixture=FIXTURES/('mx_acl_fixture_'+uuid.uuid4().hex);fixture.mkdir(parents=True)
    acl=lambda p,create=False:exact(p,create=create,fixture=True)
    acl(fixture,create=True)
    host=fixture/'host';host.mkdir();acl(host,create=True)
    remote=fixture/'files';remote.mkdir();private=remote/'content/private';private.mkdir(parents=True)
    active=private/'access.json';guard=host/'guard.json';now=time.time()
    old=dict(access_token='fake-old-only',expires_at_epoch=now+300,scopes=['fixture'])
    new=dict(access_token='fake-new-only',expires_at_epoch=now+1800,scopes=['fixture'])
    raw=(json.dumps(old)+'\n').encode();active.write_bytes(raw);guard.write_bytes(raw);acl(guard)
    registration=read(ROOT/'plans/act_time_mix_20261021/FORMAL_ACCESS_REGISTRATION_CANDIDATE.json')
    registration.update(binding_state='BOUND',execution_contract_sha256='a'*64,data_manifest_sha256='b'*64,model_manifest_sha256='c'*64)
    reg=host/'registration.json';reg.write_text(json.dumps(registration))
    class Producer:
        calls=0
        @staticmethod
        def validate_registration(r):assert r['producer_sha256']==PRODUCER_SHA and r['binding_state']=='BOUND'
        @staticmethod
        def export_mx01(audit_path,**kwargs):
            Producer.calls+=1
            assert kwargs['boundary']['unit_open'] is False and kwargs['boundary']['pending_objects']==0
            p=fixture/CANONICAL;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(new)+'\n')
            result=dict(status='MX01_ACCESS_V1_READY',access_path=str(p),access_sha256=sha(p),access_bytes=p.stat().st_size,expires_at_epoch=new['expires_at_epoch'])
            Path(audit_path).write_text(json.dumps(result));return result
    calls={'GET':0,'PUT':0};probes={};selected=[];ordering=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def target(self):
            p=urlsplit(self.path).path;assert p.startswith('/api/contents/')
            target=remote/unquote(p.removeprefix('/api/contents/'));target.resolve().relative_to(remote.resolve());return target
        def do_GET(self):
            calls['GET']+=1;p=self.target()
            if not p.is_file():self.send_error(404);return
            raw=json.dumps(dict(type='file',format='base64',content=base64.b64encode(p.read_bytes()).decode())).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_PUT(self):
            calls['PUT']+=1;p=self.target();v=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            raw=base64.b64decode(v['content'],validate=True);p.parent.mkdir(parents=True,exist_ok=True)
            if p.name=='CONFIRM.json':
                assert read(guard)['access_token']=='fake-old-only';ordering.append('CONFIRM_WITH_OLD_GUARD')
            if p.name=='ACCEPTED.json':
                assert read(guard)['access_token']=='fake-new-only';ordering.append('ACCEPTED_AFTER_GUARD_PROMOTION')
            with p.open('xb') as out:out.write(raw)
            self.send_response(201);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(b'{}')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);http_thread=threading.Thread(target=server.serve_forever);http_thread.start()
    outcome={};worker_thread=None;wire=None
    try:
        sys.path.insert(0,str(ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'))
        from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk
        load_sdk()
        import requests,transport
        wire=requests.Session();wire.trust_env=False
        session=SimpleNamespace(url='http://127.0.0.1:'+str(server.server_port),token='fake-proxy-only',endpoint='fixture-exact-endpoint')
        contents=transport.contents(session,http_session=wire)
        cfg=dict(endpoint=session.endpoint,contract_sha256='a'*64,access_path=str(active),exchange_base=str(remote/'content/exchanges'),
                 next_unit_validity_seconds=dict(checkpoint=600),exchange_timeout_seconds=120,save_reserve_seconds=30)
        class Auth:
            def bearer(self):return read(active)['access_token']
        auth=Auth()
        class Store:
            def put(self,path,line,generation,checksum,size):
                selected.append(auth.bearer());assert selected[-1]=='fake-new-only'
                raw=Path(path).read_bytes();assert hashlib.sha256(raw).hexdigest()==checksum and len(raw)==size
                result=dict(file_id='fixture-probe',line=line,parent_id='1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI',sha256=checksum,bytes=size,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')
                probes[result['file_id']]=raw;return result
        def verify_probe(ref):
            assert read(guard)['access_token']=='fake-old-only'
            ordering.append('INDEPENDENT_PROBE_BEFORE_CONFIRM')
            raw=probes[ref['file_id']];assert hashlib.sha256(raw).hexdigest()==ref['sha256'];return len(raw)
        host_cfg=dict(endpoint=session.endpoint,contract_sha256='a'*64,host_private=str(host/'exchange'),guard_active_path=str(guard),registration_path=str(reg),
                      remote_exchange_base='/content/exchanges',remote_private='/content/private',remote_active_path='/content/private/access.json',save_reserve_seconds=30,next_unit_validity_seconds=cfg['next_unit_validity_seconds'])
        host_cfg['route_mode']='DIRECT'
        exchange=Exchange(fixture,host_cfg,contents,Producer,verify_probe,acl,qualification=True)
        worker=BoundaryAccess(cfg,remote/'content/run',auth,Store(),sleep=lambda s:time.sleep(min(s,.02)));(remote/'content/run').mkdir()
        def work():
            try:outcome['result']=worker.boundary('checkpoint','C0-step25')
            except BaseException as e:outcome['error_type']=type(e).__name__
        worker_thread=threading.Thread(target=work);worker_thread.start();deadline=time.monotonic()+90;stages=[]
        state_path=remote/'content/run/STATE.json'
        while worker_thread.is_alive() and time.monotonic()<deadline:
            if state_path.exists():
                state=read(state_path)
                if state.get('stage')=='NEED_ACCESS':stages.append(exchange.tick(state))
            time.sleep(.02)
        worker_thread.join(timeout=3)
        assert not worker_thread.is_alive() and 'error_type' not in outcome,outcome
        assert outcome['result']['status']=='NEXT_UNIT_ACCESS_READY' and Producer.calls==1
        assert selected==['fake-new-only'] and sha(guard)==sha(active)
        assert 'OFFERED' in stages and 'ACTIVE_CONFIRMED' in stages and calls['PUT']==4
        assert ordering==['INDEPENDENT_PROBE_BEFORE_CONFIRM','CONFIRM_WITH_OLD_GUARD','ACCEPTED_AFTER_GUARD_PROMOTION']
        # Restarting this same event cannot repeat producer/PUT/activation.
        resumed=Exchange(fixture,host_cfg,contents,Producer,verify_probe,acl,qualification=True)
        old_request=read(next((remote/'content/exchanges').glob('*/REQUEST.json')))
        reject(lambda:resumed.tick(dict(stage='NEED_ACCESS',request_id=old_request['request_id'])))
        assert Producer.calls==1 and calls['PUT']==4
        # An unresolved worker event directory is likewise not reopened.
        active.write_bytes(raw)
        repeated=BoundaryAccess(cfg,remote/'content/run',auth,Store(),sleep=lambda s:None)
        reject(lambda:repeated.boundary('checkpoint','C0-step25'))
        active.write_text(json.dumps(new)+'\n')
        (remote/'content/run/STOP').write_text('fixture pause')
        for kind in ('checkpoint','save'):
            try:worker.boundary(kind,'MUST-NOT-START')
            except RuntimeError:pass
            else:raise AssertionError('STOP allowed new work')
        worker.cfg['next_unit_validity_seconds']['save']=180
        assert worker.boundary('save','EXISTING-OUTPUT',save_only=True)['status']=='CURRENT_ACCESS_VALID'
        assert Producer.calls==1 and calls['PUT']==4
        acl(guard);acl(host);acl(host/'exchange')
        result=dict(status='LOCALHOST_CONTENTS_WINDOWS_ACL_EXCHANGE_PASS',fixture=str(fixture),actual_HTTP=calls,producer_fixture_calls=Producer.calls,
                    real_OAuth_POSTs=0,Google_requests=0,VM_calls=0,real_grant_reads=0,worker_used_original_auth=True,worker_thread_exited=True,
                    ordering=ordering,restarted_event_rejected=True,unresolved_worker_event_rejected=True,
                    STOP_blocks_new_work_but_allows_closed_output_save=True,
                    guard_final_sha256=sha(guard),production_cloud='NOT_RUN')
        (fixture/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
    finally:
        if worker_thread is not None and worker_thread.is_alive():
            (remote/'content/run/STOP').write_text('fixture stop');worker_thread.join(timeout=3)
        server.shutdown();server.server_close();http_thread.join(timeout=3)
        if wire is not None:wire.close()


if __name__=='__main__':main()
