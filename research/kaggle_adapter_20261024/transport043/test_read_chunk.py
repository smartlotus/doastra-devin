import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import re
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
import zipfile
from research.kaggle_adapter_20261024.transport043 import read_chunk as r

DATA=b'abcdefghij'*100
TAG='"fixture-v1"'


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self):
        match=re.fullmatch(r'bytes=(\d+)-(\d+)',self.headers.get('Range',''))
        if not match or self.headers.get('If-Range')!=TAG:
            self.send_response(400);self.end_headers();return
        start,end=map(int,match.groups());body=DATA[start:end+1]
        self.send_response(200 if self.path=='/ignore' else 206)
        self.send_header('ETag','"fixture-v2"' if self.path=='/changed' else TAG)
        self.send_header('Content-Range',f'bytes {start+1 if self.path=="/wrong" else start}-{end}/{len(DATA)}')
        self.send_header('Content-Length',str(len(body)));self.end_headers()
        if self.path in ('/truncate','/timeout'):
            self.wfile.write(body[:17]);self.wfile.flush()
            if self.path=='/timeout':time.sleep(1)
            self.close_connection=True
        else:self.wfile.write(body)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        r.OUT.mkdir(parents=True,exist_ok=True)
    @classmethod
    def tearDownClass(cls):cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=r.OUT);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.entity=dict(etag=TAG,total=len(DATA),zipped=False,filename='f')
    def fetch(self,path,start=0,end=99):
        # Deliberate test-only HTTP loopback; production config permits HTTPS only.
        port=self.server.server_port
        cfg=f'url = "http://127.0.0.1:{port}{path}"\nproto = "=http"\nsilent\nmax-time = 0.3\nretry = 0\n'
        cfg+=f'header = "Range: bytes={start}-{end}"\n'
        cfg+='header = '+r.previous.quote('If-Range: '+TAG)+'\n'
        raw=self.root/(path[1:]+'.bin');headers=self.root/(path[1:]+'.headers')
        code=r.curl_transfer(cfg,raw,headers,1)
        return raw,headers,code
    def test_real_range_and_contiguous_resume(self):
        raw,h,code=self.fetch('/ok',0,99)
        first=r.accept_chunk(raw,h,code,0,99,self.entity)
        raw2,h2,code2=self.fetch('/next',100,199)
        second=r.accept_chunk(raw2,h2,code2,100,199,self.entity)
        self.assertEqual(raw.read_bytes()+raw2.read_bytes(),DATA[:200])
        spec=dict(ref='lotus30/fixture/1',name='f',row={'bytes':len(DATA),'sha256':hashlib.sha256(DATA).hexdigest()},staging_sha256='f'*64)
        state=dict(spec,entity=self.entity,chunks=[first,second])
        self.assertEqual(r.validate_state(state,spec,self.root),200)
        raw.write_bytes(b'x'*100)
        with self.assertRaises(ValueError):r.validate_state(state,spec,self.root)
    def test_real_server_ignoring_range_never_appends(self):
        raw,h,code=self.fetch('/ignore');original=raw.read_bytes()
        with self.assertRaisesRegex(r.ResumeRejected,'206'):r.accept_chunk(raw,h,code,0,99,self.entity)
        self.assertEqual(raw.read_bytes(),original)
    def test_real_entity_change_and_bad_range_rejected(self):
        for path in ('/changed','/wrong'):
            raw,h,code=self.fetch(path)
            with self.assertRaises(r.ResumeRejected):r.accept_chunk(raw,h,code,0,99,self.entity)
    def test_real_truncation_and_timeout_prefix_accepted_with_metadata(self):
        for path,expected_code in (('/truncate',18),('/timeout',28)):
            raw,h,code=self.fetch(path)
            self.assertEqual(code,expected_code)
            accepted=r.accept_chunk(raw,h,code,0,99,self.entity)
            self.assertEqual(accepted['bytes'],17);self.assertEqual(raw.read_bytes(),DATA[:17])
    def test_no_strong_etag_or_unknown_representation_refused(self):
        url='https://storage.googleapis.com/bucket/f'
        response=NS(url=url,status_code=200,request=NS(url=url,method='GET',headers={'Accept':'*/*'}),
                    headers={'ETag':TAG,'Content-Length':str(len(DATA))})
        row=dict(bytes=len(DATA),sha256=hashlib.sha256(DATA).hexdigest())
        self.assertEqual(r.identity(response,'f',row),self.entity)
        for tag in ('','W/"weak"'):
            response.headers['ETag']=tag
            with self.assertRaises(r.ResumeRejected):r.identity(response,'f',row)
    def test_final_raw_and_zip_sha(self):
        row=dict(bytes=len(DATA),sha256=hashlib.sha256(DATA).hexdigest())
        spec=dict(ref='lotus30/fixture/1',name='f',row=row,staging_sha256='f'*64)
        for zipped in (False,True):
            source=self.root/('z' if zipped else 'r');destination=self.root/('outz' if zipped else 'outr');destination.mkdir()
            if zipped:
                with zipfile.ZipFile(source,'w') as z:z.writestr('f',DATA)
            else:source.write_bytes(DATA)
            entity=dict(self.entity,total=source.stat().st_size,zipped=zipped,filename='f.zip' if zipped else 'f')
            state=dict(spec,entity=entity,chunks=[dict(path=str(source),start=0,bytes=source.stat().st_size,sha256=r.sha(source))])
            result=r.complete(state,spec,destination,self.root)
            self.assertTrue(result['original_sha_verified'])


if __name__=='__main__':unittest.main()
