"""Real loopback HTTP exercises; no cloud allocation or credentials."""
from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import os
import requests
from research.b1_range_restore_20261024 import restore
from research.pusht_formal_act_20261024.portable_unit.access_boundary import ScopedStop


class RangeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'.runtime')
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = bytes(range(251))*41
        self.mode = 'good'
        self.calls = []
        self.ensure_calls = 0
        self.limits = []
        self.stop_at = None
        self.boundary = SimpleNamespace(base=self.root, inflight=False)
        def ensure():
            self.assertFalse(self.boundary.inflight)
            self.ensure_calls += 1
            if self.stop_at == self.ensure_calls:
                (self.root/'STOP').touch()
            if (self.root/'STOP').exists():
                raise ScopedStop('fixture STOP')
        self.boundary.ensure = ensure
        owner = self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                owner.calls.append(self.headers['Range'])
                start, end = map(int, self.headers['Range'][6:].split('-'))
                data = owner.data[start:end+1]
                if owner.mode == 'truncated': data = data[:-1]
                if owner.mode == 'oversized': data += b'x'
                if owner.mode == 'corrupt': data = bytes([data[0]^1])+data[1:]
                self.send_response(200 if owner.mode == 'ignored' else 206)
                if owner.mode != 'missing':
                    self.send_header('Content-Range', f'bytes {start+int(owner.mode == "wrong")}-{end}/{len(owner.data)}')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        def close():
            self.server.shutdown()
            self.server.server_close()
            thread.join()
        self.addCleanup(close)
        def request(method, url, expected, **kwargs):
            self.assertTrue(self.boundary.inflight)
            return requests.request(method, url, timeout=(2, 2), **kwargs)
        self.objects = SimpleNamespace(api=SimpleNamespace(request=request), module=SimpleNamespace(
            API=f'http://127.0.0.1:{self.server.server_port}/', identifier=lambda value: value))
        self.reference = dict(file_id='original-id', bytes=len(self.data), sha256=hashlib.sha256(self.data).hexdigest())
        @contextmanager
        def bounded(seconds):
            self.limits.append(seconds)
            yield
        self.bounded = bounded

    def run_restore(self, name='out'):
        return restore(self.reference, self.root/name, self.objects, self.boundary, self.bounded, range_bytes=1024)

    def test_real_http_exact_reassembly_and_closed_renewal_boundaries(self):
        result = self.run_restore()
        self.assertEqual((self.root/'out').read_bytes(), self.data)
        self.assertEqual(result['ranges'], 11)
        self.assertEqual(self.ensure_calls, 12)
        self.assertEqual(self.limits, [120]*11)
        self.assertEqual(self.calls[0], 'bytes=0-1023')
        self.assertEqual(self.calls[-1], 'bytes=10240-10290')
        self.assertFalse((self.root/'out.pending').exists())

    def test_invalid_http_responses_preserve_attempt_without_replay(self):
        for mode in ('ignored', 'wrong', 'missing', 'truncated', 'oversized'):
            with self.subTest(mode=mode):
                self.mode = mode
                before = len(self.calls)
                with self.assertRaises(ValueError): self.run_restore(mode)
                self.assertEqual(len(self.calls)-before, 1)
                self.assertFalse((self.root/mode).exists())
                self.assertTrue((self.root/(mode+'.pending')).exists())
                with self.assertRaises(FileExistsError): self.run_restore(mode)
                self.assertEqual(len(self.calls)-before, 1)
                self.assertFalse(self.boundary.inflight)

    def test_whole_sha_mismatch_never_commits(self):
        self.mode = 'corrupt'
        with self.assertRaisesRegex(ValueError, 'SHA'): self.run_restore()
        self.assertEqual(len(self.calls), 11)
        self.assertFalse((self.root/'out').exists())

    def test_stop_between_ranges_and_after_final_range(self):
        for stop_at in (2, 12):
            with self.subTest(stop_at=stop_at):
                self.ensure_calls = 0
                self.calls.clear()
                (self.root/'STOP').unlink(missing_ok=True)
                self.stop_at = stop_at
                with self.assertRaises(ScopedStop): self.run_restore(str(stop_at))
                self.assertEqual(len(self.calls), stop_at-1)
                self.assertFalse((self.root/str(stop_at)).exists())
                self.assertFalse(self.boundary.inflight)

    def test_existing_destination_preserved(self):
        (self.root/'out').write_bytes(b'previous')
        with self.assertRaises(FileExistsError): self.run_restore()
        self.assertEqual((self.root/'out').read_bytes(), b'previous')
        self.assertEqual(self.calls, [])

    def test_destination_race_cannot_overwrite_other_writer(self):
        original_link = os.link
        def race(source, target):
            Path(target).write_bytes(b'other writer')
            return original_link(source, target)
        with patch('research.b1_range_restore_20261024.os.link', side_effect=race):
            with self.assertRaises(FileExistsError): self.run_restore()
        self.assertEqual((self.root/'out').read_bytes(), b'other writer')
        self.assertEqual((self.root/'out.pending').read_bytes(), self.data)


if __name__ == '__main__':
    unittest.main()
