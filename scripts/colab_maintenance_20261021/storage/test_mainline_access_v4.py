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

import mainline_access_v4 as module
from publish_assets_windows import native_lock


class Boundary(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='mainline_v4_http_fixture_',dir=module.REPORT/'.private'))
        self.addCleanup(self.remove_fixture)
        master=self.root/module.MASTER_REL;master.parent.mkdir(parents=True)
        master.with_name('auth.lock').touch()
        (self.root/module.TARGET_REL).parent.mkdir(parents=True)
        info=dict(client_id='fixture-client',client_secret='fixture-secret',
            refresh_token='fixture-refresh',token='fixture-access',token_uri=module.OAUTH,
            scopes=sorted(module.SCOPES),expiry=(datetime.now(timezone.utc)+timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M:%S.%fZ'))
        master.write_text(json.dumps(info));self.original=master.read_bytes()
        self.posts=0;self.gets=0;self.fail_post=False;self.fail_get=False;outer=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                outer.posts+=1
                data=parse_qs(self.rfile.read(int(self.headers['Content-Length'])).decode())
                assert data['client_id']==['fixture-client'] and data['refresh_token']==['fixture-refresh']
                if outer.fail_post:code,body=500,dict(error='temporarily_unavailable')
                else:code,body=200,dict(access_token='fixture-issued',token_type='Bearer',expires_in=3600,scope=' '.join(sorted(module.SCOPES)))
                raw=json.dumps(body).encode();self.send_response(code)
                self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
            def do_GET(self):
                outer.gets+=1;raw=json.dumps(dict(id=module.ENV_ID,size='4531578880')).encode()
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
        p=self.root.resolve();p.relative_to((module.REPORT/'.private').resolve())
        if not p.name.startswith('mainline_v4_http_fixture_'):raise ValueError('Unexpected cleanup path')
        shutil.rmtree(p)

    def close_server(self):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=3)

    def call(self,**kwargs):
        return module.export_mainline(self.root/'audit.json',minimum=300,
            _fixture_root=self.root,_fixture_session=self.session,**kwargs)

    def test_explicit_force_hits_one_HTTP_POST_even_when_cache_valid(self):
        result=self.call(force_refresh=True)
        self.assertEqual(result['status'],'MAINLINE_ACCESS_V2_READY')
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
        self.assertEqual(result['status'],'MAINLINE_ACCESS_V2_READY')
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

    def test_reader_preflight_missing_and_corrupt_refuse_before_auth(self):
        for changed in ({'READER_REL':'reports/nonexistent_reader.py'},{'READER_SHA':'0'*64}):
            with patch.multiple(module,**changed):
                with self.assertRaises(ValueError):self.call(force_refresh=True)
        self.assertEqual(self.posts,0);self.assertEqual(self.gets,0)
        self.assertEqual((self.root/module.MASTER_REL).read_bytes(),self.original)
        self.assertFalse((self.root/'audit.json.intent').exists())

    def test_existing_direct_and_proxy_route_decisions_without_settings_changes(self):
        self.assertEqual(module.network_route({}),({},'DIRECT_WHEN_NO_SYSTEM_PROXY'))
        proxy='http://127.0.0.1:1094'
        self.assertEqual(module.network_route({'https':proxy})[0],{'http':proxy,'https':proxy})
        with self.assertRaises(ValueError):module.network_route({'https':'http://foreign.invalid:8080'})



    def test_real_production_factory_uses_pinned_tls10_and_explicit_direct(self):
        with patch('requests.utils.get_environ_proxies',return_value={}):
            session=module.production_session('DIRECT')
        try:
            self.assertEqual(session.doastra_timeouts,(10,20))
            self.assertEqual(session.doastra_route,'DIRECT_WHEN_NO_SYSTEM_PROXY')
            self.assertFalse(session.trust_env);self.assertIsNot(session.verify,False)
        finally:session.close()


    def test_producer_route_override_is_narrow_and_explicit(self):
        old=os.environ.pop('ACT_PRODUCER_ROUTE',None)
        try:
            self.assertEqual(module.producer_route('DIRECT'),'DIRECT')
            os.environ['ACT_PRODUCER_ROUTE']='EXISTING_LOOPBACK_PROXY'
            self.assertEqual(module.producer_route('DIRECT'),'EXISTING_LOOPBACK_PROXY')
            with self.assertRaises(ValueError):module.producer_route('AUTO_EXISTING')
            os.environ['ACT_PRODUCER_ROUTE']='AUTO_EXISTING'
            with self.assertRaises(ValueError):module.producer_route('DIRECT')
        finally:
            os.environ.pop('ACT_PRODUCER_ROUTE',None)
            if old is not None:os.environ['ACT_PRODUCER_ROUTE']=old


if __name__=='__main__':unittest.main()
