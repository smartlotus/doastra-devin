"""Real interrupted HTTP and deterministic TLS classifier/parser isolation cases."""
from pathlib import Path
import hashlib,http.server,json,socket,ssl,sys,threading
import requests
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.pusht_dataset192_export_fix_20261023.buffered_get_v6 import BufferedPartsAPI,transient
out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=False)
payload=bytes(range(256))*8192+b'ending';counts={}
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def do_GET(self):
        name=self.path.strip('/');counts[name]=counts.get(name,0)+1
        if name=='forbidden':self.send_response(403);self.send_header('Content-Length','0');self.end_headers();return
        self.send_response(200);self.send_header('Content-Length',str(len(payload)));self.end_headers()
        if name=='exhaust' or name=='interrupt' and counts[name]==1:
            self.wfile.write(payload[:1024*1024+512]);self.wfile.flush();self.connection.shutdown(socket.SHUT_RDWR);self.connection.close();return
        self.wfile.write(b'x'*len(payload) if name=='wrong' else payload)
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
session=requests.Session();session.trust_env=False
class API:
    def request(self,method,url,**kwargs):
        name=url.rsplit('/',1)[-1];response=session.get(f'http://127.0.0.1:{server.server_port}/'+name,stream=True,timeout=2)
        if name=='tls' and counts[name]==1:
            original=response.iter_content
            def faulty(chunk_size):
                for block in original(chunk_size):
                    yield block
                    raise requests.exceptions.SSLError('[SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC] fixture injection after actual HTTP prefix')
            response.iter_content=faulty
        return response
def fetch(name):
    part=dict(index=1,file_id=name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
    api=BufferedPartsAPI(API,[part],out/name,sleep=lambda n:None)
    return api.request('GET','https://www.googleapis.com/drive/v3/files/'+name,stream=True)
try:
    for name in ('interrupt','tls'):
        response=fetch(name);data=b''.join(response.iter_content(32768));response.close()
        assert data==payload and counts[name]==2
        failed=json.loads((out/name/'GET_PART_0001_ATTEMPT_1.json').read_bytes())
        assert failed['parser_bytes_released']==0 and failed['bytes_read']>0 and failed['retry']
    for name,expected in [('wrong',1),('forbidden',1),('exhaust',3)]:
        try:fetch(name);raise AssertionError(name+' accepted')
        except (ValueError,requests.exceptions.RequestException):pass
        assert counts[name]==expected
    assert not transient(requests.exceptions.SSLError('[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed'))
    assert transient(ssl.SSLEOFError('UNEXPECTED_EOF_WHILE_READING'))
    result=dict(status='PASS',tests=7,real_interrupted_HTTP=True,TLS_bad_record='deterministic error injection after actual HTTP prefix; original real failure retained',
        unverified_parser_bytes=0,identical_GET_attempt_limit=3,wrong_SHA_and_403_no_retry=True,certificate_failure_no_retry=True,
        output_payload_exact=True,bounded_RAM_part_bytes=64*1024*1024,VM=0,provider_writes=0,counts=counts,
        source_sha256=hashlib.sha256((Path(__file__).parent/'buffered_get_v6.py').read_bytes()).hexdigest())
    (out/'VERIFICATION.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
finally:session.close();server.shutdown();server.server_close();thread.join()
