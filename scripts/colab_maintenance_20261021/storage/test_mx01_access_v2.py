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

import mx01_access_v2 as module
from publish_assets_windows import native_lock


class Boundary(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='mx01_v2_http_fixture_',dir=module.REPORT/'.private'))
        self.addCleanup(self.remove_fixture)
        self.registration=dict(scope_id='MX-FORMAL-V1',line='mx01',owner_thread=module.OWNER_THREAD,namespace_parent_id=module.ENV_ID,namespace_manifest_sha256=module.NAMESPACE_SHA,producer_sha256=module.digest(Path(module.__file__).read_bytes()),binding_state='BOUND',execution_contract_sha256='1'*64,data_manifest_sha256='2'*64,model_manifest_sha256='3'*64,owner_private_active_path='.runtime/mx01_formal_v1/private/access.json')
        self.boundary=dict(unit_open=False,pending_objects=0,scientific_write_inflight=False,unit_id='fixture_step_010',previous_slot_sha256='4'*64)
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
                outer.gets+=1;raw=json.dumps(dict(id=module.ENV_ID,mimeType='application/vnd.google-apps.folder',appProperties={'doastra_line':'mx01'})).encode()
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
        if not resolved.name.startswith('mx01_v2_http_fixture_'):raise ValueError('Unexpected cleanup path')
        shutil.rmtree(resolved)

    def close_server(self):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=3)

    def call(self,**kwargs):
        return module.export_mx01(self.root/'audit.json',registration=self.registration,boundary=self.boundary,request_id='qualification_renewal',event_kind='qualify',minimum=300,
            _fixture_root=self.root,_fixture_session=self.session,**kwargs)

    def test_explicit_force_hits_one_HTTP_POST_even_when_cache_valid(self):
        result=self.call(force_refresh=True)
        self.assertEqual(result['status'],'MX01_ACCESS_V1_READY')
        self.assertEqual(self.posts,1);self.assertEqual(result['OAuth_refresh_POSTs'],1)
        self.assertEqual(result['OAuth_refresh_HTTP_status'],200)
        self.assertTrue(result['force_refresh_requested']);self.assertTrue(result['master_written'])
        self.assertEqual(self.gets,1)
        value=json.loads((self.root/module.TARGET_REL).read_bytes())
        self.assertEqual(set(value),{'access_token','expires_at_epoch','scopes'})
        self.assertEqual(value['access_token'],'fixture-issued')
        self.assertFalse(result['VM_slot_readback']);self.assertFalse(result['VM_provider_probe'])
        with self.assertRaises(FileExistsError):self.call(force_refresh=True)
        self.assertEqual(self.posts,1)

    def test_normal_cached_mode_does_not_claim_forced_refresh(self):
        result=self.call(force_refresh=False)
        self.assertEqual(result['status'],'MX01_ACCESS_V1_READY')
        self.assertEqual(self.posts,0);self.assertEqual(result['OAuth_refresh_POSTs'],0)
        self.assertFalse(result['force_refresh_requested']);self.assertFalse(result['master_written'])
        self.assertEqual((self.root/module.MASTER_REL).read_bytes(),self.original)

    def test_conflicting_modes_refuse_before_HTTP(self):
        with self.assertRaises(ValueError):self.call(force_refresh=True,cached_only=True)
        self.assertEqual(self.posts,0);self.assertEqual(self.gets,0)

    def test_real_shared_file_lock_blocks_second_writer_before_POST(self):
        lock=(self.root/module.MASTER_REL).with_name('auth.lock')
        with native_lock(lock):result=self.call(force_refresh=True)
        self.assertEqual(result['status'],'NOT_CONFIRMED')
        self.assertEqual(result['error_type'],'BlockingIOError');self.assertEqual(self.posts,0)

    def test_provider_retry_cannot_create_second_refresh_POST(self):
        self.fail_post=True;result=self.call(force_refresh=True)
        self.assertEqual(result['status'],'NOT_CONFIRMED')
        self.assertEqual(self.posts,1);self.assertEqual(result['OAuth_refresh_POSTs'],1)
        self.assertEqual((self.root/module.MASTER_REL).read_bytes(),self.original)
        self.assertFalse((self.root/module.TARGET_REL).exists())
        self.assertEqual(result['OAuth_refresh_HTTP_status'],500)
        self.assertEqual(result['OAuth_error_enum'],'temporarily_unavailable')

    def test_metadata_failure_retains_real_refresh_and_local_save_evidence(self):
        self.fail_get=True;result=self.call(force_refresh=True)
        self.assertEqual(result['status'],'NOT_CONFIRMED')
        self.assertEqual(result['stage'],'METADATA_GET_ONLY_NOT_VM_PUBLICATION')
        self.assertEqual(self.posts,1);self.assertEqual(result['OAuth_refresh_HTTP_status'],200)
        self.assertTrue(result['master_written']);self.assertTrue(result['local_access_full_readback'])
        self.assertTrue((self.root/module.TARGET_REL).is_file())
        self.assertEqual(len(result['access_sha256']),64)

    def test_actual_short_provider_expiry_is_retained_and_not_extended(self):
        self.lifetime=240;started=datetime.now(timezone.utc).timestamp()
        result=self.call(force_refresh=True)
        self.assertEqual(result['status'],'NOT_CONFIRMED')
        self.assertEqual(self.posts,1);self.assertEqual(result['OAuth_refresh_HTTP_status'],200)
        self.assertGreaterEqual(result['provider_expiry_epoch'],started+239)
        self.assertLessEqual(result['provider_expiry_epoch'],started+245)
        self.assertEqual(result['provider_expiry_epoch'],result['expires_at_epoch'])
        self.assertTrue(result['master_written']);self.assertFalse(result['local_access_full_readback'])
        self.assertFalse((self.root/module.TARGET_REL).exists());self.assertEqual(self.gets,0)

    def test_cached_only_insufficient_validity_refuses_without_POST(self):
        master=self.root/module.MASTER_REL;value=json.loads(master.read_bytes())
        value['expiry']=(datetime.now(timezone.utc)+timedelta(seconds=30)).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
        master.write_text(json.dumps(value));before=master.read_bytes()
        result=self.call(cached_only=True)
        self.assertEqual(result['status'],'NOT_CONFIRMED');self.assertEqual(self.posts,0)
        self.assertEqual(master.read_bytes(),before);self.assertFalse(result['master_written'])
        self.assertFalse((self.root/module.TARGET_REL).exists())

    def test_unresolved_intent_refuses_without_replaying_or_overwriting(self):
        intent=self.root/'audit.json.intent';intent.write_text('{"prior":"unknown"}')
        before=intent.read_bytes()
        with self.assertRaises(FileExistsError):self.call(force_refresh=True)
        self.assertEqual(intent.read_bytes(),before);self.assertEqual(self.posts,0)
        self.assertFalse((self.root/'audit.json').exists())

    def test_non_qualification_force_and_real_master_session_injection_refused(self):
        with self.assertRaises(ValueError):
            module.export_mx01(self.root/'a.json',registration=self.registration,boundary=self.boundary,request_id='renew_001',event_kind='renew',
                             minimum=300,force_refresh=True,_fixture_root=self.root,_fixture_session=self.session)
        with self.assertRaises(ValueError):
            module.export_mx01(self.root/'b.json',registration=self.registration,boundary=self.boundary,request_id='qualification_renewal',event_kind='qualify',
                             minimum=300,force_refresh=True,_fixture_session=self.session)
        self.assertEqual(self.posts,0);self.assertEqual(self.gets,0)
        self.assertEqual((self.root/module.MASTER_REL).read_bytes(),self.original)

    def test_provider_scope_change_is_not_written_or_labelled_ready(self):
        self.scope=[next(iter(module.SCOPES))]
        result=self.call(force_refresh=True)
        self.assertEqual(result['status'],'NOT_CONFIRMED');self.assertEqual(self.posts,1)
        self.assertEqual(result['OAuth_refresh_HTTP_status'],200)
        self.assertFalse(result['master_written']);self.assertFalse((self.root/module.TARGET_REL).exists())

    def test_needed_refresh_preserves_provider_expiry_in_access_and_audit(self):
        master=self.root/module.MASTER_REL;value=json.loads(master.read_bytes())
        value['expiry']=(datetime.now(timezone.utc)+timedelta(seconds=30)).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
        master.write_text(json.dumps(value));started=datetime.now(timezone.utc).timestamp()
        self.lifetime=900;result=self.call()
        self.assertEqual(result['status'],'MX01_ACCESS_V1_READY');self.assertEqual(self.posts,1)
        self.assertFalse(result['force_refresh_requested'])
        actual=json.loads((self.root/module.TARGET_REL).read_bytes())['expires_at_epoch']
        self.assertEqual(actual,result['provider_expiry_epoch'])
        self.assertGreaterEqual(actual,started+899);self.assertLessEqual(actual,started+905)
        self.assertEqual(result['target'],'.runtime/drive_transport_20261021/private/short/access-mx01.json')

    def test_unbound_registration_prepares_but_cannot_export(self):
        self.registration.update(binding_state='UNBOUND',data_manifest_sha256=None,model_manifest_sha256=None)
        self.assertFalse(module.validate_registration(self.registration,require_bound=False)['ready'])
        with self.assertRaises(ValueError):self.call()
        self.assertEqual(self.posts,0);self.assertEqual(self.gets,0)
        self.assertFalse((self.root/'audit.json.intent').exists())

    def test_open_unit_or_pending_write_refuses_before_grant(self):
        for change in ({'unit_open':True},{'pending_objects':1},{'scientific_write_inflight':True}):
            old=self.boundary.copy();self.boundary.update(change)
            with self.assertRaises(ValueError):self.call()
            self.boundary=old
        self.assertEqual(self.posts,0);self.assertEqual(self.gets,0)
        self.assertFalse((self.root/'audit.json.intent').exists())

    def test_registered_checkpoint_closed_boundary_reuses_valid_cache(self):
        r=module.export_mx01(self.root/'audit.json',registration=self.registration,boundary=self.boundary,
            request_id='checkpoint_010',event_kind='checkpoint',minimum=300,
            _fixture_root=self.root,_fixture_session=self.session)
        self.assertEqual(r['status'],'MX01_ACCESS_V1_READY');self.assertEqual(self.posts,0)
        self.assertEqual(r['scope_id'],'MX-FORMAL-V1');self.assertEqual(r['event_kind'],'checkpoint')



    def test_production_factory_keeps_explicit_DIRECT_and_TLS10(self):
        with patch('requests.utils.get_environ_proxies',return_value={}):
            session=module.production_session('DIRECT')
        try:
            self.assertEqual(session.doastra_timeouts,(10,20))
            self.assertEqual(session.doastra_route,'DIRECT_WHEN_NO_SYSTEM_PROXY')
            self.assertIsNot(session.verify,False)
        finally:session.close()

    def test_missing_archived_namespace_refuses_before_any_auth(self):
        with patch.object(module,'NAMESPACE_REL','reports/nonexistent_mx_namespace.json'):
            with self.assertRaises(ValueError):module.validate_registration(self.registration,require_bound=False)
            with self.assertRaises(ValueError):self.call()
        self.assertEqual(self.posts,0);self.assertEqual(self.gets,0)


if __name__=='__main__':unittest.main()
