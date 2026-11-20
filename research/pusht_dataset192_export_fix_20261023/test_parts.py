"""Actual local HTTP PUT/GET, production parts and reassembly, tiny fake bytes."""
from pathlib import Path
import hashlib,http.server,io,json,shutil,sys,tarfile,threading,time
import requests
root=Path(sys.argv[1]).resolve();source=Path(sys.argv[2]).resolve()
root.mkdir(parents=True,exist_ok=False);cold=root/'new_runtime';cold.mkdir()
sys.path.insert(0,str(source));from prepare import prepare
package=prepare(root/'package')
with tarfile.open(package['archive']) as tar:tar.extractall(cold,filter='data')
sys.path.insert(0,str(cold))
from sharded import publish,read_archive,restore
from readback_boundary import ReadbackBoundary
from boundary import SCOPES

objects=root/'provider';objects.mkdir();requests_seen=[]
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_PUT(self):
        data=self.rfile.read(int(self.headers['Content-Length']));(objects/self.path[1:]).write_bytes(data)
        requests_seen.append(('PUT',self.path));self.send_response(201);self.send_header('Content-Length','0');self.end_headers()
    def do_GET(self):
        data=(objects/self.path[1:]).read_bytes();requests_seen.append(('GET',self.path))
        self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
session=requests.Session();session.trust_env=False;url=f'http://127.0.0.1:{server.server_port}/'
class API:
    def verify_bytes(self,file_id,digest,size,output=None):
        h=hashlib.sha256();n=0
        with session.get(url+file_id,stream=True,timeout=2) as response:
            response.raise_for_status()
            for block in response.iter_content(4096):
                h.update(block);n+=len(block)
                if output:output.write(block)
        if n!=size or h.hexdigest()!=digest:raise ValueError('HTTP bytes differ')
        return n
class Store:
    def put(self,path,line,generation,digest,size):
        with session.put(url+generation,data=Path(path).read_bytes(),timeout=2) as response:response.raise_for_status()
        API().verify_bytes(generation,digest,size)
        return dict(file_id=generation,parent_id='fixture',line=line,generation=generation,bytes=size,sha256=digest,tier='PROVIDER_API_FULL_BYTE_SHA256_READBACK')
class Boundary:
    count=0
    def ensure(self):self.count+=1
try:
    archive=root/'original.tar';payload=bytes(range(256))*1000
    with tarfile.open(archive,'x') as tar:
        item=tarfile.TarInfo('portable/data.bin');item.size=len(payload);tar.addfile(item,io.BytesIO(payload))
    boundary=Boundary();ref=publish(archive,root/'publish',Store(),boundary,'fixture',part_bytes=32768)
    assert boundary.count==len(ref['parts'])+1
    result=read_archive(ref,API,boundary);assert result['sha256']==hashlib.sha256(archive.read_bytes()).hexdigest()
    restored=root/'restored.tar';restore(ref,API,boundary,restored);assert restored.read_bytes()==archive.read_bytes()
    with tarfile.open(restored) as tar:assert tar.extractfile('portable/data.bin').read()==payload
    bad=json.loads(json.dumps(ref));bad['parts'][0]['offset']=1
    try:read_archive(bad,API,boundary);raise AssertionError('Wrong order accepted')
    except ValueError:pass
    bad=json.loads(json.dumps(ref));bad['parts'].pop()
    try:read_archive(bad,API,boundary);raise AssertionError('Missing part accepted')
    except ValueError:pass
    bad=dict(ref,file_id=ref['descriptor']['file_id'],bytes=ref['descriptor']['bytes'])
    try:read_archive(bad,API,boundary);raise AssertionError('Descriptor masquerading as tar accepted')
    except ValueError:pass
    active=root/'expired.json';active.write_text(json.dumps(dict(access_token='fixture-only-token',expires_at_epoch=time.time()-1,scopes=sorted(SCOPES))))
    private=root/'renewal';private.mkdir();producer_calls=[]
    def producer(audit,**kwargs):
        producer_calls.append(kwargs);candidate=Path(audit).parent/'generation.json'
        candidate.write_text(json.dumps(dict(access_token='fixture-only-token',expires_at_epoch=time.time()+3500,scopes=sorted(SCOPES))))
        return dict(status='MAINLINE_ACCESS_V2_READY',access_path=str(candidate),access_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest())
    renewal=ReadbackBoundary(active,private,producer)
    renewal.inflight=True
    try:renewal.ensure();raise AssertionError('In-flight renewal accepted')
    except ValueError:pass
    renewal.inflight=False;read_archive(ref,API,renewal)
    assert len(producer_calls)==1 and producer_calls[0]['force_refresh'] is False
    target=objects/ref['parts'][0]['file_id'];target.write_bytes(b'x'*target.stat().st_size)
    try:restore(ref,API,boundary,root/'corrupt.tar');raise AssertionError('Corrupt bytes accepted')
    except ValueError:pass
    assert not (root/'corrupt.tar').exists()
    proof=dict(status='PASS',tests=8,actual_local_HTTP_PUT_GET=True,production_prepare_tar_new_root=True,original_provider_Store='UNCHANGED_QUALIFICATION_REUSED_NOT_LOCAL_GOOGLE_TEST',
               exact_tar_byte_reassembly=True,wrong_order_rejected=True,corrupt_part_rejected=True,
               missing_part_rejected=True,descriptor_as_tar_rejected=True,expired_boundary_renewed=True,inflight_renewal_refused=True,
               parts=len(ref['parts']),requests=len(requests_seen),VM=0,scientific_data=False,
               source_sha256={n:hashlib.sha256((cold/n).read_bytes()).hexdigest() for n in ('sharded.py','download.py','readback_boundary.py')})
    (root/'VERIFICATION.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof))
finally:session.close();server.shutdown();server.server_close();thread.join()
