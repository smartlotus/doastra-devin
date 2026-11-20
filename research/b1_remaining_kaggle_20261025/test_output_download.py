"""Exercise HTTP Range behavior against a local server; no Kaggle calls."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest

import requests

from .output_download import download_resumable


class RangeDownloadTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime')
        self.addCleanup(temporary.cleanup)
        self.target=Path(temporary.name)/'output.tar'
        self.responses=[];self.ranges=[]
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                owner.ranges.append(self.headers.get('Range'))
                status,headers,body=owner.responses.pop(0)
                self.send_response(status)
                for key,value in headers.items():self.send_header(key,value)
                self.end_headers();self.wfile.write(body)
            def log_message(self,*args):pass
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        def close():server.shutdown();server.server_close();thread.join()
        self.addCleanup(close)
        self.session=requests.Session();self.session.trust_env=False
        self.addCleanup(self.session.close)
        self.url='http://127.0.0.1:'+str(server.server_port)+'/output'

    def fetch(self):download_resumable(self.session,self.url,self.target,attempts=1)

    def test_valid_range_appends_exact_bytes(self):
        self.target.write_bytes(b'ab')
        self.responses=[(206,{'Content-Range':'bytes 2-5/6','Content-Length':'4'},b'cdef')]
        self.fetch()
        self.assertEqual(self.target.read_bytes(),b'abcdef');self.assertEqual(self.ranges,['bytes=2-'])

    def test_wrong_range_rejected_before_append(self):
        self.target.write_bytes(b'ab')
        self.responses=[(206,{'Content-Range':'bytes 1-4/6','Content-Length':'4'},b'bcde')]
        with self.assertRaisesRegex(ValueError,'differs'):self.fetch()
        self.assertEqual(self.target.read_bytes(),b'ab')

    def test_ignored_range_restarts_full_payload(self):
        self.target.write_bytes(b'ab')
        self.responses=[(200,{'Content-Length':'6'},b'abcdef')]
        self.fetch();self.assertEqual(self.target.read_bytes(),b'abcdef')

    def test_already_complete_requires_matching_unsatisfied_range(self):
        self.target.write_bytes(b'abcdef')
        self.responses=[(416,{'Content-Range':'bytes */6'},b'')]
        self.fetch()
        self.responses=[(416,{'Content-Range':'bytes */7'},b'')]
        with self.assertRaisesRegex(ValueError,'retained length'):self.fetch()
        self.assertEqual(self.target.read_bytes(),b'abcdef')

    def test_truncated_response_is_not_completed_and_can_resume(self):
        self.target.write_bytes(b'ab')
        self.responses=[(206,{'Content-Range':'bytes 2-5/6','Content-Length':'4'},b'cd')]
        with self.assertRaises((requests.exceptions.ChunkedEncodingError,ValueError)):self.fetch()
        retained=self.target.read_bytes()
        self.assertTrue(b'abcdef'.startswith(retained));self.assertLess(len(retained),6)
        offset=len(retained)
        self.responses=[(206,{'Content-Range':f'bytes {offset}-5/6',
            'Content-Length':str(6-offset)},b'abcdef'[offset:])]
        self.fetch();self.assertEqual(self.target.read_bytes(),b'abcdef')

    def test_conflicting_lengths_rejected_before_write(self):
        self.target.write_bytes(b'ab')
        self.responses=[(206,{'Content-Range':'bytes 2-5/6','Content-Length':'3'},b'cde')]
        with self.assertRaisesRegex(ValueError,'Conflicting'):self.fetch()
        self.assertEqual(self.target.read_bytes(),b'ab')

    def test_416_without_range_fetches_full_body_instead_of_claiming_success(self):
        self.target.write_bytes(b'abcdef')
        self.responses=[(416,{'Content-Length':'0'},b''),
                        (200,{'Content-Length':'6'},b'ABCDEF')]
        self.fetch()
        self.assertEqual(self.ranges,['bytes=6-',None])
        self.assertEqual(self.target.read_bytes(),b'ABCDEF')

    def test_416_full_fallback_does_not_loop_or_accept_another_416(self):
        self.target.write_bytes(b'ab')
        self.responses=[(416,{'Content-Length':'0'},b''),
                        (416,{'Content-Range':'bytes */2','Content-Length':'0'},b'')]
        with self.assertRaises(ValueError):self.fetch()
        self.assertEqual(self.ranges,['bytes=2-',None])
        self.assertEqual(self.target.read_bytes(),b'ab')


if __name__=='__main__':unittest.main()
