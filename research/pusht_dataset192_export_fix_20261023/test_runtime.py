"""Real loopback HTTP and filesystem tests against a freshly unpacked runtime."""
import argparse
import hashlib
import http.server
import json
from pathlib import Path
import shutil
import socket
import sys
import threading
import time
import unittest

args = argparse.ArgumentParser(); args.add_argument('--runtime', required=True); args.add_argument('--evidence', required=True)
options = args.parse_args(); sys.path.insert(0, options.runtime)
from download import fetch, sha, save, verified_cache, DownloadFailure, POLICY
from boundary import HostBoundary, WorkerBoundary, SCOPES
from failure import preserve
import tarfile

PAYLOAD = bytes(range(256)) * 1024
COUNTS = {}


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *a): pass
    def do_GET(self):
        self.close_connection = True
        name = self.path.split('?')[0].strip('/')
        count = COUNTS.get(name, 0); COUNTS[name] = count + 1
        if name == 'forbidden':
            self.send_response(403); self.send_header('Content-Length', '0'); self.end_headers(); return
        offset = int(self.headers.get('Range', 'bytes=0-')[6:].split('-')[0])
        partial = offset > 0
        self.send_response(200 if name == 'ignored' else (206 if partial else 200))
        self.send_header('Content-Length', str(len(PAYLOAD) - offset))
        self.send_header('Connection', 'close')
        self.send_header('ETag', '"fixture-original"')
        if partial: self.send_header('Content-Range', f'bytes {offset + (1 if name == "wrongrange" else 0)}-{len(PAYLOAD)-1}/{len(PAYLOAD)}')
        self.end_headers()
        if name in ('resume', 'wrongrange', 'ignored', 'exhaust') and (count == 0 or name == 'exhaust'):
            self.wfile.write(PAYLOAD[offset:offset + 65536]); self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR); self.connection.close(); return
        data = PAYLOAD[offset:]
        if name == 'wrongsha': data = b'x' * len(data)
        self.wfile.write(data); self.wfile.flush()


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True); cls.thread.start()
    @classmethod
    def tearDownClass(cls): cls.server.shutdown(); cls.server.server_close(); cls.thread.join()
    def setUp(self):
        self.root = Path(options.evidence) / self._testMethodName; self.root.mkdir(parents=True)
        self.access = self.root / 'access.json'
        save(self.access, dict(access_token='fixture-only-token', expires_at_epoch=time.time()+3600, scopes=sorted(SCOPES)))
        self.ref = dict(root='fixture_root', ordinal=1, file_id='fixture-id', bytes=len(PAYLOAD), sha256=hashlib.sha256(PAYLOAD).hexdigest())
    def get(self, name, **kw):
        policy = dict(POLICY, connect_timeout=1, read_timeout=1, object_seconds=10, save_reserve=1, backoff_seconds=[0,0])
        return fetch(self.ref, self.root/'download', self.access, policy=policy,
                     fixture_url=f'http://127.0.0.1:{self.server.server_port}/{name}', **kw)
    def fail(self, name, code):
        with self.assertRaisesRegex(DownloadFailure, code): self.get(name)
        receipt = json.loads((self.root/'download/RESULT.json').read_bytes())
        self.assertFalse(receipt['cache_reusable']); self.assertFalse((self.root/'download/raw.tar').exists())
        self.assertNotIn('fixture-only-token', json.dumps(receipt))
        return receipt
    def test_success_cache(self):
        self.get('ok'); self.assertEqual(sha(verified_cache(self.root/'download/RESULT.json')), self.ref['sha256'])
        (self.root/'download/raw.tar').unlink()
        with self.assertRaises(DownloadFailure): verified_cache(self.root/'download/RESULT.json')
    def test_interrupted_correct_range(self):
        result = self.get('resume'); self.assertEqual(len(result['attempts']), 2)
        self.assertEqual(result['attempts'][1]['offset'], 65536)
        self.assertEqual(result['attempts'][1]['http_status'], 206)
        self.assertTrue((self.root/'download/ATTEMPT_1.json').exists())
    def test_wrong_range_terminal(self):
        r=self.fail('wrongrange','CONTENT_RANGE_MISMATCH'); self.assertEqual(len(r['attempts']),2)
    def test_ignored_range_terminal(self):
        r=self.fail('ignored','RANGE_NOT_HONORED'); self.assertEqual(len(r['attempts']),2)
    def test_hash_terminal(self):
        r=self.fail('wrongsha','SHA256_MISMATCH'); self.assertEqual(len(r['attempts']),1)
    def test_403_terminal(self):
        r=self.fail('forbidden','HTTP_403'); self.assertEqual(len(r['attempts']),1)
        evidence=self.root/'download_evidence';evidence.mkdir()
        shutil.copytree(self.root/'download',evidence/'object1')
        proof=preserve(self.root,dict(status='FAILED',raw_archives_verified=0,local_cache_durable=False))
        with tarfile.open(proof['path']) as tar:
            names=tar.getnames();self.assertIn('download_evidence/object1/RESULT.json',names)
            self.assertFalse(any('access' in n or n.endswith('.tar') for n in names))
            saved=json.load(tar.extractfile('download_evidence/object1/RESULT.json'))
            self.assertEqual(saved['failure_code'],'HTTP_403')
    def test_three_attempt_bound(self):
        r=self.fail('exhaust','GET_ATTEMPTS_EXHAUSTED'); self.assertEqual(len(r['attempts']),3)
    def test_expiry_pre_get(self):
        value=json.loads(self.access.read_bytes());value['expires_at_epoch']=time.time()-1;save(self.access,value)
        r=self.fail('expired','ACCESS_RESERVE');self.assertEqual(r['attempts'],[])
        self.assertEqual(COUNTS.get('expired',0),0)
    def test_stop_pre_get(self):
        stop=self.root/'STOP';stop.touch()
        with self.assertRaisesRegex(DownloadFailure,'OWNER_STOP'): self.get('stopped',stop_path=stop)
        self.assertEqual(COUNTS.get('stopped',0),0)
    def exchange(self, confirm=True, drift=False):
        vm=self.root/'vm';(vm/'private').mkdir(parents=True);shutil.copyfile(self.access,vm/'private/access.json')
        host=self.root/'host.json';shutil.copyfile(self.access,host)
        context=dict(task_id='fixture',endpoint='local-fixture',notebook_uuid='fixture-uuid',source_packet_sha256='0'*64)
        class Contents:
            def upload(_, source, target): shutil.copyfile(source,target)
            def download(_, source, target): shutil.copyfile(source,target)
        calls=[]
        def producer(audit, **kwargs):
            calls.append(kwargs);candidate=Path(audit).parent/'generation.json'
            value=json.loads(self.access.read_bytes());value['expires_at_epoch']=time.time()+3500
            save(candidate,value)
            return dict(status='MAINLINE_ACCESS_V2_READY',access_path=str(candidate),access_sha256=sha(candidate))
        def probe(slot,rid):
            # Actual candidate HTTP read through the same production fetch.
            result=fetch(self.ref,self.root/'activation_probe',slot,policy=dict(POLICY,backoff_seconds=[0,0]),
                         fixture_url=f'http://127.0.0.1:{self.server.server_port}/probe')
            if drift:
                value=json.loads(slot.read_bytes());value['expires_at_epoch']+=1;save(slot,value)
            return dict(file=str(self.root/'activation_probe/raw.tar'),sha256=result['identity']['sha256'],bytes=len(PAYLOAD))
        def verify(proof,candidate):
            self.assertEqual(sha(proof['file']),proof['sha256'])
        worker=WorkerBoundary(vm,context,probe,wait_seconds=2)
        controller=HostBoundary(Contents(),str(vm),self.root/'controller',host,context,producer,verify)
        errors=[];result=[]
        def run():
            try:result.append(worker.ensure(force=True))
            except Exception as exc:errors.append(type(exc).__name__+':'+str(exc))
        thread=threading.Thread(target=run);thread.start();deadline=time.time()+5
        while thread.is_alive() and time.time()<deadline:
            try:
                if confirm or not controller.events: controller.tick()
            except (FileNotFoundError, PermissionError):pass
            except ValueError:
                if not drift:raise
            time.sleep(.02)
        thread.join(3);self.assertFalse(thread.is_alive());self.assertEqual(len(calls),1)
        return vm,host,errors,result
    def test_boundary_confirm_actual_expiry(self):
        vm,host,errors,result=self.exchange();self.assertFalse(errors);self.assertEqual(len(result),1)
        self.assertEqual(host.read_bytes(),(vm/'private/access.json').read_bytes())
        self.assertTrue((vm/'READY_boundary_1.json').exists())
    def test_unconfirmed_boundary_refuses_next(self):
        vm,host,errors,result=self.exchange(confirm=False);self.assertTrue(errors);self.assertFalse(result)
        self.assertEqual(host.read_bytes(),self.access.read_bytes())
        self.assertEqual((vm/'private/access.json').read_bytes(),self.access.read_bytes())
    def test_active_slot_drift_refused(self):
        vm,host,errors,result=self.exchange(drift=True);self.assertTrue(errors);self.assertFalse(result)
        self.assertEqual(host.read_bytes(),self.access.read_bytes())
    def test_inflight_switch_refused(self):
        vm=self.root/'vm';(vm/'private').mkdir(parents=True);shutil.copyfile(self.access,vm/'private/access.json')
        worker=WorkerBoundary(vm,{},None);worker.inflight=True
        with self.assertRaisesRegex(ValueError,'No credential switch'):worker.ensure(force=True)
        self.assertFalse((vm/'ACCESS_REQUEST.json').exists())


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(RuntimeTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    save(Path(options.evidence)/'RESULT.json',dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
         status='PASS' if result.wasSuccessful() else 'FAIL',real_HTTP=True,real_file_IO=True,VM=0,model=0,
         provider=False,scientific_arrays_exported=False,runtime_root=str(Path(options.runtime).resolve())))
    raise SystemExit(0 if result.wasSuccessful() else 1)
