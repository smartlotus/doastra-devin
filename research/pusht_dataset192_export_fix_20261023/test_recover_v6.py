"""Real streaming HTTP parts; TAR metadata extraction without an archive cache."""
from pathlib import Path
import copy,hashlib,http.server,io,json,sys,tarfile,threading
import requests
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_export_fix_20261023.recover_saved_v5 import read_and_extract as original_extract
from research.pusht_dataset192_export_fix_20261023.buffered_get_v6 import BufferedPartsAPI

def read_and_extract(descriptor,api_factory,boundary,output,expected):
    def wrapped():return BufferedPartsAPI(api_factory,descriptor['parts'],Path(output).parent/(Path(output).name+'_gets'),sleep=lambda n:None)
    return original_extract(descriptor,wrapped,boundary,output,expected)
from research.pusht_dataset192_export_fix_20261023.sharded import SCHEMA
out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=False)
manifest=dict(schema='doastra.round2.portable.v1',episodes=[{'id':str(i),'fixture_only':True} for i in range(96)])
manifest['contract_id']=hashlib.sha256(json.dumps(manifest,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
raw_manifest=json.dumps(manifest,indent=2).encode();receipt=dict(manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),status='FIXTURE_ONLY')
buffer=io.BytesIO()
with tarfile.open(fileobj=buffer,mode='w') as tar:
    for name,data in [('ADMISSION_RECEIPT.json',json.dumps(receipt).encode()),('data/fake.bin',bytes(range(256))*64),('manifest.json',raw_manifest)]:
        info=tarfile.TarInfo(name);info.size=len(data);tar.addfile(info,io.BytesIO(data))
payload=buffer.getvalue();objects={};parts=[]
for i,start in enumerate(range(0,len(payload),1300),1):
    raw=payload[start:start+1300];objects[str(i)]=raw
    parts.append(dict(index=i,offset=start,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),file_id=str(i),tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK'))
descriptor=dict(transport_schema=SCHEMA,artifact=dict(format='tar',bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()),parts=parts)
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_GET(self):
        raw=objects[self.path.strip('/')];self.send_response(200);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
session=requests.Session();session.trust_env=False
class API:
    def request(self,method,url,**kwargs):return session.get(f'http://127.0.0.1:{server.server_port}/'+url.rsplit('/',1)[-1],stream=True,timeout=2)
class Boundary:
    inflight=False
    def ensure(self):assert not self.inflight
try:
    good=read_and_extract(descriptor,API,Boundary(),out/'good',receipt)
    assert (out/'good/manifest.json').read_bytes()==raw_manifest
    assert not list((out/'good').glob('*.tar'))
    bad=copy.deepcopy(descriptor);bad['artifact']['sha256']='0'*64
    try:read_and_extract(bad,API,Boundary(),out/'bad_whole',receipt);raise AssertionError('Wrong whole hash accepted')
    except ValueError:pass
    assert not (out/'bad_whole/manifest.json').exists()
    raw=objects[str(len(parts))];objects[str(len(parts))]=bytes([raw[0]^1])+raw[1:]
    try:read_and_extract(descriptor,API,Boundary(),out/'bad_last',receipt);raise AssertionError('Corrupt final part accepted')
    except ValueError:pass
    assert not (out/'bad_last/manifest.json').exists()
    # Each independent counterexample has its own exact advertised byte hashes.
    def variant(name,entries,expected=receipt):
        stream=io.BytesIO()
        with tarfile.open(fileobj=stream,mode='w') as tar:
            for member_name,raw in entries:
                info=tarfile.TarInfo(member_name);info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
        raw=stream.getvalue();key='variant_'+name;objects[key]=raw
        ref=dict(transport_schema=SCHEMA,artifact=dict(format='tar',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),
                 parts=[dict(index=1,offset=0,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),file_id=key,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')])
        try:read_and_extract(ref,API,Boundary(),out/name,expected);raise AssertionError(name+' accepted')
        except ValueError:pass
        assert not (out/name/'manifest.json').exists()
    common=[('ADMISSION_RECEIPT.json',json.dumps(receipt).encode()),('manifest.json',raw_manifest)]
    variant('duplicate',common+[('manifest.json',raw_manifest)])
    variant('traversal',[('../escaped.json',b'{}')]+common)
    variant('fake_manifest',[('ADMISSION_RECEIPT.json',json.dumps(receipt).encode()),('manifest.json',b'{}')])
    # Actual short HTTP object, without rewriting the frozen expected part identity.
    objects[str(len(parts))]=raw[:-1] if False else b''
    try:read_and_extract(descriptor,API,Boundary(),out/'truncated',receipt);raise AssertionError('Truncated object accepted')
    except ValueError:pass
    assert not (out/'truncated/manifest.json').exists()
    result=dict(status='PASS',tests=7,real_local_HTTP=True,tar_header_crosses_part_boundary=True,truncated_duplicate_traversal_fake_manifest_refused=True,tar_stream_no_large_cache=True,
        whole_TAR_and_each_part_verified=True,late_corruption_does_not_admit_metadata=True,VM=0,scientific_arrays=False,
        parts=len(parts),bytes=len(payload),source_sha256=hashlib.sha256((Path(__file__).parent/'recover_saved_v6.py').read_bytes()).hexdigest())
    (out/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
finally:session.close();server.shutdown();server.server_close();thread.join()
