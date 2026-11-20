import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch, Mock
from research.pi0_modelscope_env_20261028 import resumable_download as d

BODY = b'abcdef'
SHA = hashlib.sha256(BODY).hexdigest()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        self.server.requests.append(dict(self.headers))
        offset = int(self.headers.get('Range', 'bytes=0-').split('=')[1].split('-')[0])
        mode = self.path
        if mode == '/416':
            self.send_response(416); self.end_headers(); return
        range_response = offset and mode != '/ignore'
        self.send_response(206 if range_response else 200)
        data = BODY[offset:] if range_response else BODY
        if range_response:
            start = offset+1 if mode == '/bad-range' else offset
            self.send_header('Content-Range', f'bytes {start}-5/6')
        self.send_header('ETag', 'e2' if mode == '/changed' else 'e1')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data[:-1] if mode == '/truncate' else data)
        self.close_connection = True

class DownloadTests(unittest.TestCase):
    def setUp(self):
        # Loopback transfer tests must not depend on the host's current disk;
        # the explicit floor test below still exercises the refusal path.
        self._disk_patch = patch.object(
            d.shutil, 'disk_usage',
            return_value=type('Disk', (), {'free': 10**15})(),
        )
        self._disk_patch.start()

    def tearDown(self):
        self._disk_patch.stop()

    def test_modelscope_base_route_cannot_drift_to_latest_or_hf(self):
        with patch.object(d, 'download', return_value={}) as fetch:
            url='https://www.modelscope.cn/models/lerobot/pi0_base/resolve/'+d.PI0_BASE_REVISION+'/model.safetensors'
            d.download_pi0_base(url,'fixture')
            self.assertEqual(fetch.call_args.kwargs['expected_sha256'],d.PI0_BASE_SHA256)
            self.assertEqual(fetch.call_args.kwargs['expected_size'],14005618584)
            for bad in [url.replace(d.PI0_BASE_REVISION,'latest'),url.replace('www.modelscope.cn','huggingface.co')]:
                with self.assertRaises(ValueError):d.download_pi0_base(bad,'fixture')
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.server.requests = []
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.thread.join()
    def url(self, path='/normal'):
        return f'http://127.0.0.1:{self.server.server_port}{path}'
    def partial(self, target, url, content=b'abc'):
        p = target.with_name(target.name+'.partial'); p.write_bytes(content)
        m = p.with_name(p.name+'.json')
        m.write_text(json.dumps(dict(expected_sha256=SHA, expected_size=6, etag='e1',
                        url_sha256=hashlib.sha256(url.encode()).hexdigest())))
        return p, m
    def test_real_resume_range_if_range_and_atomic_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)/'model.bin'; p,m=self.partial(t,self.url())
            result=d.download(self.url(),t,expected_size=6,expected_sha256=SHA)
            self.assertEqual(t.read_bytes(),BODY); self.assertFalse(p.exists()); self.assertFalse(m.exists())
            self.assertEqual(self.server.requests[-1]['Range'],'bytes=3-')
            self.assertEqual(self.server.requests[-1]['If-Range'],'e1')
            self.assertEqual(result['status'],'complete')
    def test_bad_resume_responses_preserve_partial_and_metadata(self):
        for path in ['/ignore','/changed','/bad-range','/416']:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                t=Path(tmp)/'x';p,m=self.partial(t,self.url(path)); before=m.read_bytes()
                with self.assertRaises(OSError):d.download(self.url(path),t,expected_size=6,expected_sha256=SHA)
                self.assertEqual(p.read_bytes(),b'abc');self.assertEqual(m.read_bytes(),before)
                self.assertFalse(t.exists());self.assertFalse(t.with_name('x.lock').exists())
    def test_complete_partial_commits_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)/'x';self.partial(t,self.url('/416'),BODY)
            before=len(self.server.requests)
            d.download(self.url('/416'),t,expected_size=6,expected_sha256=SHA)
            self.assertEqual(len(self.server.requests),before);self.assertEqual(t.read_bytes(),BODY)
    def test_hash_failure_and_truncation_never_publish(self):
        for path,sha in [('/normal','0'*64),('/truncate',SHA)]:
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                t=Path(tmp)/'x'
                with self.assertRaises(OSError):d.download(self.url(path),t,expected_size=6,expected_sha256=sha)
                self.assertFalse(t.exists());self.assertTrue(t.with_name('x.partial').exists())
    def test_cache_reuse_rehashes_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)/'x';t.write_bytes(BODY)
            before=len(self.server.requests)
            d.download(self.url(),t,expected_size=6,expected_sha256=SHA)
            self.assertEqual(len(self.server.requests),before)
            t.write_bytes(b'123456')
            with self.assertRaises(OSError):d.download(self.url(),t,expected_size=6,expected_sha256=SHA)
    def test_identity_mismatch_lock_and_floor_fail_before_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)/'x';p,m=self.partial(t,self.url('/other'))
            before=len(self.server.requests)
            with self.assertRaises(ValueError):d.download(self.url(),t,expected_size=6,expected_sha256=SHA)
            self.assertEqual(p.read_bytes(),b'abc');self.assertEqual(len(self.server.requests),before)
            lock=t.with_name('x.lock');lock.write_text('existing owner')
            with self.assertRaises(FileExistsError):d.download(self.url(),t,expected_size=6,expected_sha256=SHA)
            self.assertEqual(lock.read_text(),'existing owner')
        with tempfile.TemporaryDirectory() as tmp, patch.object(d.shutil,'disk_usage') as disk:
            disk.return_value.free=1
            with self.assertRaises(OSError):d.download(self.url(),Path(tmp)/'x',expected_size=6,expected_sha256=SHA)
    def test_explicit_byte_and_time_budgets(self):
        with tempfile.TemporaryDirectory() as tmp:
            t=Path(tmp)/'x'
            with self.assertRaises(ValueError):d.download(self.url(),t,expected_size=6,expected_sha256=SHA,max_bytes=5)
            clock = SimpleNamespace(monotonic=Mock(side_effect=[0.0,2.0]), time=d.time.time)
            with patch.object(d,'time',clock), self.assertRaises(TimeoutError):
                d.download(self.url(),t,expected_size=6,expected_sha256=SHA,max_seconds=1)
            self.assertFalse(t.exists())
    def test_requires_hash_and_https_outside_loopback(self):
        with tempfile.TemporaryDirectory() as tmp:
            for url,sha in [('http://example.test/x',SHA),(self.url(),None)]:
                with self.assertRaises(ValueError):d.download(url,Path(tmp)/'x',expected_sha256=sha)

if __name__=='__main__':unittest.main()
