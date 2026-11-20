import io, json, tempfile, unittest
from pathlib import Path
from .contents import CAP, digest
from .store_backend import Backend, PARENT, LINE, API

class Response:
    def __init__(self, value): self.value=value
    def __enter__(self): return self
    def __exit__(self,*args): return False
    def iter_content(self, chunk_size):
        raw=json.dumps(self.value).encode()
        for i in range(0,len(raw),chunk_size): yield raw[i:i+chunk_size]

class APIStub:
    def __init__(self, listing, payload=b''):
        self.listing=listing; self.payload=payload; self.calls=[]
    def request(self, method, url, params, stream):
        self.calls.append((method,url,params,stream)); return Response(self.listing)
    def verify_bytes(self, file_id, sha, size, output):
        if digest(self.payload)!=sha or len(self.payload)!=size: raise ValueError('stub mismatch')
        output.write(self.payload); return len(self.payload)

class StoreStub:
    def __init__(self, root, api): self.private=root; self.api=api; self.put_calls=[]
    def put(self, source, line, key, sha, size):
        self.put_calls.append((source,line,key,sha,size))
        return dict(parent_id=PARENT,line=LINE,generation=key,sha256=sha,bytes=size,
                    tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK',file_id='file_1')

class BackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); self.root.mkdir(exist_ok=True)
        self.key='b1-t1-'+'a'*64
    def tearDown(self): self.tmp.cleanup()
    def backend(self, listing=None, payload=b'payload'):
        api=APIStub(listing or {},payload); return Backend(StoreStub(self.root,api)),api
    def valid_row(self, payload=b'payload'):
        sha=digest(payload)
        return dict(id='file_1',name=self.key+'-'+sha,size=str(len(payload)),parents=[PARENT],
                    appProperties={'sha256':sha,'doastra_line':LINE})
    def test_key_and_put_are_strict_and_durable(self):
        backend,_=self.backend();
        for key in ('bad', 'b1-t1-'+'A'*64, 'b1-t1-'+'a'*63):
            with self.assertRaises(ValueError): backend.key(key)
        result=backend.put(self.key,b'x')
        self.assertEqual(result,dict(sha256=digest(b'x'),bytes=1))
        self.assertTrue((self.root/(self.key+'.source')).exists())
        with self.assertRaises(FileExistsError): backend.put(self.key,b'x')
        with self.assertRaises(ValueError): backend.put(self.key,b'')
        with self.assertRaises(ValueError): backend.put(self.key,b'x'*(CAP+1))
    def test_get_verifies_query_metadata_and_bytes(self):
        payload=b'payload'; backend,api=self.backend({'files':[self.valid_row(payload)]},payload)
        self.assertEqual(backend.get(self.key),payload)
        params=api.calls[0][2]; self.assertIn("'"+PARENT+"' in parents",params['q']); self.assertEqual(params['pageSize'],2)
    def test_get_rejects_missing_ambiguous_oversized_and_malformed_metadata(self):
        for listing in ({}, {'files':[self.valid_row(),self.valid_row()]}, {'nextPageToken':'next','files':[self.valid_row()]}, {'files':{}}, {'files':[dict(self.valid_row(),appProperties=None)]}, {'files':[dict(self.valid_row(),parents=None)]}, {'files':[dict(self.valid_row(),size='not-int')]}):
            backend,_=self.backend(listing)
            with self.assertRaises((ValueError,FileNotFoundError)):
                backend.get(self.key)
        oversized={'files':[dict(self.valid_row(b'x'*(CAP+1)))]}
        backend,_=self.backend(oversized,b'x'*(CAP+1))
        with self.assertRaises(ValueError): backend.get(self.key)
    def test_get_rejects_provider_byte_mismatch(self):
        row=self.valid_row(b'payload'); backend,_=self.backend([row],b'changed')
        with self.assertRaises(ValueError): backend.get(self.key)

if __name__=='__main__': unittest.main()
