"""Real local files/Windows locks and localhost HTTP; zero Google/VM calls."""
from datetime import datetime,timezone,timedelta
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import requests
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs

import smolvla_access_v4 as module
import time
import ctypes
import windows_auth_lock_v2 as native
from publish_assets_windows import native_lock


class Boundary(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='smol_v4_http_fixture_',dir=module.REPORT/'.private'))
        self.addCleanup(self.remove_fixture)
        master=self.root/module.MASTER_REL;master.parent.mkdir(parents=True)
        master.with_name('auth.lock').touch()
        (self.root/module.TARGET_REL).parent.mkdir(parents=True)
        info=dict(client_id='fixture-client',client_secret='fixture-secret',
            refresh_token='fixture-refresh',token='fixture-access',token_uri=module.OAUTH,
            scopes=sorted(module.SCOPES),expiry=(datetime.now(timezone.utc)+timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M:%S.%fZ'))
        master.write_text(json.dumps(info));self.original=master.read_bytes()
        self.posts=0;self.gets=0;self.fail_post=False;self.fail_get=False;self.lifetime=3600;self.scope=sorted(module.SCOPES);outer=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                outer.posts+=1
                data=parse_qs(self.rfile.read(int(self.headers['Content-Length'])).decode())
                assert data['client_id']==['fixture-client'] and data['refresh_token']==['fixture-refresh']
                if outer.fail_post:code,body=500,dict(error='temporarily_unavailable')
                else:code,body=200,dict(access_token='fixture-issued',token_type='Bearer',expires_in=outer.lifetime,scope=' '.join(outer.scope))
                raw=json.dumps(body).encode();self.send_response(code)
                self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
            def do_GET(self):
                outer.gets+=1;raw=json.dumps(dict(id=module.ENV_ID,mimeType='application/vnd.google-apps.folder',appProperties={'doastra_line':'smolvla'})).encode()
                self.send_response(503 if outer.fail_get else 200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever);self.thread.start()
        self.addCleanup(self.close_server)
        base='http://127.0.0.1:'+str(self.server.server_address[1]);self.wire=requests.Session();self.wire.trust_env=False
        self.addCleanup(self.wire.close)
        outer=self
        class FixtureTransport:
            def request(self,method,url,**kwargs):
                assert (method=='POST' and url==module.OAUTH) or (method=='GET' and url.startswith('https://www.googleapis.com/drive/v3/files/'))
                kwargs['timeout']=(2,2)
                return outer.wire.request(method,base+('/token' if method=='POST' else '/metadata'),**kwargs)
            def close(self):pass
        self.session=FixtureTransport()

    def remove_fixture(self):
        resolved=self.root.resolve();resolved.relative_to((module.REPORT/'.private').resolve())
        if not resolved.name.startswith('smol_v4_http_fixture_'):raise ValueError('Unexpected cleanup path')
        shutil.rmtree(resolved)

    def close_server(self):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=3)

    def register(self):
        self.deadline=time.time()+3
        self.expiry=time.time()+3600
        request=dict(request_id='qualification_renewal',stage='NEED_CREDENTIAL',
            protocol='doastra.b1.T1.kernel_free.v1',deadline_epoch=self.deadline,
            required_validity_seconds=1290,endpoint='fixture-only',previous_slot_sha256='a'*64)
        (self.root/'HOST_EVENT_INTENT.json').write_text(json.dumps(dict(request=request,
            scope='FAKE_SCOPE',scientific_contract_sha256='b'*64,worker_session_open=True,
            opened_root=None,scientific_write_inflight=False,pending_objects=0)))

    def call(self,**kwargs):
        if not hasattr(self,'deadline'):self.register()
        options=dict(request_id='qualification_renewal',event_kind='qualify',minimum=300,
            original_event_deadline=self.deadline,actual_old_access_expiry=self.expiry,
            consumer_reserve=1290,old_access_safety_reserve_seconds=900,max_lock_wait=.6,force_refresh=True,
            _fixture_root=self.root,_fixture_session=self.session)
        options.update(kwargs)
        return module.export_smol(self.root/'audit.json',**options)

    def hold(self):
        create,close=native.native_api();path=(self.root/module.MASTER_REL).with_name('auth.lock')
        handle=create(str(path),0xC0000000,0,None,3,0x80,None)
        self.assertNotEqual(handle,ctypes.c_void_p(-1).value)
        return lambda:close(handle)

    def delayed_release(self,action=lambda:None):
        close=self.hold()
        def release():
            time.sleep(.15)
            try:action()
            finally:close()
        thread=threading.Thread(target=release);thread.start();self.addCleanup(thread.join)

    def test_native_contention_release_one_producer_POST(self):
        self.delayed_release();result=self.call()
        self.assertEqual(result['status'],'SMOL_ACCESS_V1_READY')
        self.assertEqual(self.posts,1);self.assertEqual(self.gets,1)
        self.assertGreater(result['lock_attempts'],1)
        self.assertTrue(all(e['winerror']==32 for e in result['lock_native_error_history']))
        self.assertTrue(result['producer_intent_created'])
        with self.assertRaises(FileExistsError):self.call()
        self.assertEqual(self.posts,1)

    def test_native_timeout_zero_POST_and_no_intent(self):
        close=self.hold()
        try:result=self.call(max_lock_wait=.08)
        finally:close()
        self.assertEqual(result['status'],'NOT_CONFIRMED');self.assertEqual(self.posts,0)
        self.assertEqual(result['native_lock_winerror'],32)
        self.assertFalse(result['producer_intent_created']);self.assertFalse(result['grant_read_started'])
        self.assertFalse((self.root/'audit.json.intent').exists())
        with self.assertRaises(FileExistsError):self.call()

    def test_old_slot901_stops_near_one_second_not_twenty(self):
        self.register();self.expiry=time.time()+901
        close=self.hold();started=time.monotonic()
        try:result=self.call(max_lock_wait=20)
        finally:close()
        elapsed=time.monotonic()-started
        self.assertEqual(result['status'],'NOT_CONFIRMED');self.assertEqual(self.posts,0)
        self.assertEqual(result['native_lock_winerror'],32)
        self.assertGreater(elapsed,.7);self.assertLess(elapsed,1.5)
        self.assertFalse(result['producer_intent_created'])

    def test_original_deadline_not_wait_budget_extends(self):
        self.register();self.deadline=time.time()+.06
        path=self.root/'HOST_EVENT_INTENT.json';data=json.loads(path.read_text());data['request']['deadline_epoch']=self.deadline;path.write_text(json.dumps(data))
        close=self.hold()
        try:result=self.call(max_lock_wait=1)
        finally:close()
        self.assertEqual(result['status'],'NOT_CONFIRMED');self.assertEqual(self.posts,0)
        self.assertLess(result['lock_waited_seconds'],.3)

    def test_actual_expiry_reserve_zero_POST(self):
        self.register();self.expiry=time.time()+100
        result=self.call();self.assertEqual(result['lock_attempts'],0)
        self.assertEqual(result['status'],'NOT_CONFIRMED');self.assertEqual(self.posts,0)
        self.assertFalse(result['grant_read_started'])

    def test_native_access_denied_single_attempt_zero_POST(self):
        path=(self.root/module.MASTER_REL).with_name('auth.lock')
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.SetFileAttributesW.argtypes=[ctypes.c_wchar_p,ctypes.c_ulong]
        self.assertTrue(kernel.SetFileAttributesW(str(path),1))
        try:result=self.call()
        finally:kernel.SetFileAttributesW(str(path),0x80)
        self.assertEqual(result['native_lock_winerror'],5);self.assertEqual(result['lock_attempts'],1)
        self.assertEqual(result['lock_classification'],'ACCESS_DENIED');self.assertEqual(self.posts,0)
        self.assertFalse(result['grant_read_started'])

    def test_native_missing_lock_single_attempt_zero_POST(self):
        (self.root/module.MASTER_REL).with_name('auth.lock').unlink()
        result=self.call();self.assertEqual(result['native_lock_winerror'],2)
        self.assertEqual(result['lock_attempts'],1);self.assertEqual(self.posts,0)

    def test_audit_appears_during_wait_preserved_zero_POST(self):
        path=self.root/'audit.json';raw=b'{"status":"OTHER_EXISTING_FINAL"}'
        self.delayed_release(lambda:path.write_bytes(raw))
        with self.assertRaises(FileExistsError):self.call()
        self.assertEqual(path.read_bytes(),raw);self.assertEqual(self.posts,0)
        self.assertFalse((self.root/'audit.json.intent').exists())

    def test_producer_intent_appears_during_wait_preserved_zero_POST(self):
        path=self.root/'audit.json.intent';raw=b'{"prior_event":true}'
        self.delayed_release(lambda:path.write_bytes(raw))
        with self.assertRaises(FileExistsError):self.call()
        self.assertEqual(path.read_bytes(),raw);self.assertEqual(self.posts,0)

    def test_same_event_concurrency_one_claim_one_POST(self):
        self.register();self.delayed_release();out=[]
        thread=threading.Thread(target=lambda:out.append(self.call()));thread.start()
        stop=time.monotonic()+2
        while not (self.root/'S_BOUNDARY_PRODUCER_CLAIM.json').exists() and time.monotonic()<stop:time.sleep(.005)
        with self.assertRaises(FileExistsError):self.call()
        thread.join(3);self.assertFalse(thread.is_alive());self.assertEqual(len(out),1)
        self.assertEqual(out[0]['status'],'SMOL_ACCESS_V1_READY');self.assertEqual(self.posts,1)

    def test_bridge_changes_while_waiting_no_POST(self):
        self.register();path=self.root/'HOST_EVENT_INTENT.json'
        self.delayed_release(lambda:path.write_text('{}'))
        result=self.call();self.assertEqual(result['status'],'NOT_CONFIRMED')
        self.assertEqual(self.posts,0);self.assertFalse(result['producer_intent_created'])

    def test_old_slot1280_above_safety900_can_renew_candidate1290(self):
        self.register();self.expiry=time.time()+1280
        self.delayed_release();result=self.call()
        self.assertEqual(result['status'],'SMOL_ACCESS_V1_READY');self.assertEqual(self.posts,1)
        self.assertEqual(result['old_access_safety_reserve_seconds'],900)
        self.assertEqual(result['boundary_consumer_candidate_reserve_seconds'],1290)
        self.assertGreater(result['expires_at_epoch']-time.time(),1290)

    def test_old_slot_at_safety900_refuses_zero_POST(self):
        self.register();self.expiry=time.time()+900
        result=self.call();self.assertEqual(result['status'],'NOT_CONFIRMED')
        self.assertEqual(result['lock_attempts'],0);self.assertEqual(self.posts,0)

    def test_initial_and_unbounded_wait_refused(self):
        with self.assertRaises(ValueError):self.call(event_kind='initial',force_refresh=False)
        with self.assertRaises(ValueError):self.call(max_lock_wait=21)
        self.assertEqual(self.posts,0);self.assertFalse((self.root/'S_BOUNDARY_PRODUCER_CLAIM.json').exists())

    def change_registration(self,**updates):
        self.register();path=self.root/'HOST_EVENT_INTENT.json'
        value=json.loads(path.read_text());value.update(updates);path.write_text(json.dumps(value))
        return value

    def test_writer_lifetime_true_atomic_safe_allows_one_POST(self):
        self.change_registration(worker_session_open=True)
        result=self.call()
        self.assertEqual(result['status'],'SMOL_ACCESS_V1_READY');self.assertEqual(self.posts,1)
        self.assertIs(result['atomic_boundary']['worker_session_open'],True)
        self.assertIsNone(result['atomic_boundary']['opened_root'])
        with self.assertRaises(FileExistsError):self.call()
        self.assertEqual(self.posts,1)

    def test_writer_lifetime_false_atomic_safe_allows_one_POST(self):
        self.change_registration(worker_session_open=False)
        result=self.call()
        self.assertEqual(result['status'],'SMOL_ACCESS_V1_READY');self.assertEqual(self.posts,1)
        self.assertIs(result['atomic_boundary']['worker_session_open'],False)

    def test_unsafe_atomic_state_refuses_even_with_session_false(self):
        for session in (True,False):
            for update in ({'opened_root':'episode42'},{'opened_root':''},
                           {'scientific_write_inflight':True},{'pending_objects':1},
                           {'pending_objects':-1}):
                with self.subTest(session=session,update=update):
                    self.change_registration(worker_session_open=session,**update)
                    with self.assertRaises(ValueError):self.call()
                    self.assertEqual(self.posts,0);self.assertEqual(self.gets,0)
                    self.assertEqual((self.root/module.MASTER_REL).read_bytes(),self.original)
                    self.assertFalse((self.root/'S_BOUNDARY_PRODUCER_CLAIM.json').exists())
                    self.assertFalse((self.root/'audit.json.intent').exists())

    def test_atomic_fields_missing_or_wrong_types_refuse_zero_POST(self):
        updates=[{'worker_session_open':None},{'worker_session_open':1},
                 {'worker_session_open':'false'},{'scientific_write_inflight':0},
                 {'pending_objects':False},{'pending_objects':0.0}]
        for update in updates:
            with self.subTest(update=update):
                self.change_registration(**update)
                with self.assertRaises(ValueError):self.call()
                self.assertEqual(self.posts,0)
        for key in ('worker_session_open','opened_root','scientific_write_inflight','pending_objects'):
            with self.subTest(missing=key):
                value=self.change_registration();value.pop(key)
                (self.root/'HOST_EVENT_INTENT.json').write_text(json.dumps(value))
                with self.assertRaises(ValueError):self.call()
                self.assertEqual(self.posts,0)

    def test_mismatched_request_binding_refuses_zero_POST(self):
        for key,value in (('request_id','other_event'),('deadline_epoch',123),
                          ('required_validity_seconds',2700),('protocol','wrong')):
            with self.subTest(key=key):
                data=self.change_registration();data['request'][key]=value
                (self.root/'HOST_EVENT_INTENT.json').write_text(json.dumps(data))
                with self.assertRaises(ValueError):self.call()
                self.assertEqual(self.posts,0)
                self.assertFalse((self.root/'S_BOUNDARY_PRODUCER_CLAIM.json').exists())

    def test_OAuth_failure_never_replayed(self):
        self.fail_post=True;result=self.call()
        self.assertEqual(result['status'],'NOT_CONFIRMED');self.assertEqual(self.posts,1)
        self.assertEqual(result['OAuth_refresh_POSTs'],1)
        with self.assertRaises(FileExistsError):self.call()
        self.assertEqual(self.posts,1)


if __name__=='__main__':unittest.main()
