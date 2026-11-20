import hashlib,json,tempfile,time,unittest
from pathlib import Path
from .source_download import download,supervise,download_child


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2]/'.runtime')
        self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        (self.root/'private').mkdir()
        (self.root/'private/access.json').write_text(json.dumps(dict(access_token='fixture',expires_at_epoch=time.time()+300)))
        self.raw=b'original immutable source bytes'
        self.ref=dict(tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',line='b1',
            parent_id='1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh',file_id='fixture',bytes=len(self.raw),sha256=hashlib.sha256(self.raw).hexdigest())
        self.calls=0;self.bad_header=False
    def get(self,url,**kw):
        self.calls+=1
        start,end=map(int,kw['headers']['Range'][6:].split('-'));raw=self.raw[start:end+1]
        class Response:
            status_code=206
            headers={'Content-Range':f'bytes {start}-{end}/{len(self.raw)}' if not self.bad_header else 'wrong'}
            def iter_content(s,n):yield raw
            def close(s):pass
        return Response()
    def test_exact_ranges_publish_verified_tar_only(self):
        download(self.root,self.ref,self,chunk_bytes=7)
        self.assertEqual((self.root/'SOURCE_PACKET.tar').read_bytes(),self.raw)
        with self.assertRaises(FileExistsError):download(self.root,self.ref,self)
    def test_range_mismatch_preserves_partial_not_ready(self):
        self.bad_header=True
        with self.assertRaises(ValueError):download(self.root,self.ref,self)
        self.assertFalse((self.root/'SOURCE_PACKET.tar').exists())
    def test_bad_full_hash_never_installs(self):
        self.ref['sha256']='0'*64
        with self.assertRaises(ValueError):download(self.root,self.ref,self)
        self.assertFalse((self.root/'SOURCE_PACKET.tar').exists())
    def test_stop_before_get(self):
        (self.root/'STOP').touch()
        with self.assertRaises(RuntimeError):download(self.root,self.ref,self)
        self.assertEqual(self.calls,0)

    def test_supervisor_timeout_records_closed_child_not_ready(self):
        import subprocess
        def runner(argv,**kw):
            self.assertEqual(kw['timeout'],240)
            raise subprocess.TimeoutExpired(argv,240)
        result=supervise(self.root,runner=runner)
        self.assertTrue(result['child_closed'])
        self.assertEqual(result['status'],'SOURCE_RESTORE_FAILED')
        self.assertFalse((self.root/'source').exists())
        with self.assertRaises(FileExistsError):supervise(self.root,runner=runner)

    def test_http_failure_records_range_without_credentials(self):
        from unittest.mock import patch
        self.bad_header=True
        (self.root/'SOURCE_PROVIDER.json').write_text(json.dumps(self.ref))
        class Session:
            def __enter__(s):return self
            def __exit__(s,*args):pass
        with patch('requests.Session',Session):
            self.assertEqual(download_child(self.root),1)
        value=json.loads((self.root/'SOURCE_DOWNLOAD_FAILURE.json').read_bytes())
        self.assertEqual(value['phase'],'validate_range')
        self.assertEqual(value['http_status'],206)
        self.assertEqual(value['range_start'],0)
        self.assertNotIn('fixture',json.dumps(value))

    def test_real_child_failure_survives_supervisor(self):
        import shutil
        from . import source_download
        shutil.copyfile(source_download.__file__,self.root/'source_download.py')
        (self.root/'SOURCE_PROVIDER.json').write_text('{invalid secret material')
        value=supervise(self.root)
        self.assertTrue(value['child_closed'])
        self.assertEqual(value['download_failure']['phase'],'read_reference')
        self.assertEqual(value['download_failure']['error_type'],'JSONDecodeError')
        self.assertNotIn('secret',json.dumps(value))
        self.assertFalse((self.root/'source').exists())

    def test_next_range_transport_error_has_no_previous_http_status(self):
        from types import SimpleNamespace
        def get(url,**kw):
            if self.calls:raise ConnectionError('private URL must not be recorded')
            return self.get(url,**kw)
        diagnostic={}
        with self.assertRaises(ConnectionError):
            download(self.root,self.ref,SimpleNamespace(get=get),chunk_bytes=7,diagnostic=diagnostic)
        self.assertEqual(diagnostic['phase'],'range_get')
        self.assertEqual(diagnostic['range_start'],7)
        self.assertNotIn('http_status',diagnostic)
