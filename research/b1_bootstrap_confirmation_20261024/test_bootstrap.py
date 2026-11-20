"""Installed SDK base64 PUT over trusted local TLS with a slow receiver."""
from pathlib import Path
import base64,datetime,hashlib,http.server,ipaddress,json,socket,ssl,sys,threading,time
from types import SimpleNamespace
import requests
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import rsa

ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts/colab_maintenance_20261021/execution/b1_windows_v2'))
from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import load_sdk
load_sdk()
import importlib.util
transport_path=ROOT/'reports/branch1_fresh120_prepare_20261024/host/direct_transport_v1.py'
spec=importlib.util.spec_from_file_location('b1_existing_direct_test',transport_path)
transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
from upload_confirmation import ConfirmingContents,UploadUnknown
from research.pusht_dataset192_export_fix_20261023.bootstrap_packet import prepare,materialize

out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=False)
source=ROOT/'.runtime/b1_range_successor_20261024/source001/SOURCE_PACKET.tar'
packet=prepare(source,out/'packed');remote=out/'remote';remote.mkdir()
key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
subject=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'DATA192 local fixture')])
now=datetime.datetime.now(datetime.timezone.utc)
cert=(x509.CertificateBuilder().subject_name(subject).issuer_name(subject).public_key(key.public_key())
      .serial_number(x509.random_serial_number()).not_valid_before(now-datetime.timedelta(minutes=1))
      .not_valid_after(now+datetime.timedelta(hours=1))
      .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]),critical=False)
      .add_extension(x509.BasicConstraints(ca=True,path_length=None),critical=True).sign(key,hashes.SHA256()))
(out/'local-ca.pem').write_bytes(cert.public_bytes(serialization.Encoding.PEM))
(out/'local-key.pem').write_bytes(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
events=[];seen={}
class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*a):pass
    def do_PUT(self):
        self.close_connection=True;name=self.path.split('?')[0].rsplit('/',1)[-1]
        seen[name]=seen.get(name,0)+1;n=int(self.headers['Content-Length']);start=time.time()
        if name in ('old_source.tar','SOURCE_PACKET.gz.part000'):time.sleep(12)
        try:
            raw=self.rfile.read(n)
            events.append(dict(name=name,method='PUT',expected_body_bytes=n,received_body_bytes=len(raw),elapsed=time.time()-start))
            if len(raw)!=n:return
            value=json.loads(raw);data=base64.b64decode(value['content'])
            (remote/name).write_bytes(data if name!='corrupt.bin' else b'wrong')
            if name in ('lost.bin','corrupt.bin'):
                self.connection.shutdown(socket.SHUT_RDWR);self.connection.close();return
            body=json.dumps({'type':'file','name':name}).encode()
            self.send_response(200);self.send_header('Content-Length',str(len(body)));self.send_header('Connection','close');self.end_headers();self.wfile.write(body)
        except (OSError,ValueError):pass
    def do_GET(self):
        self.close_connection=True;name=self.path.split('?')[0].rsplit('/',1)[-1];path=remote/name
        if not path.exists():self.send_response(404);self.send_header('Content-Length','0');self.end_headers();return
        body=json.dumps(dict(type='file',format='base64',content=base64.b64encode(path.read_bytes()).decode())).encode()
        events.append(dict(name=name,method='GET',bytes=path.stat().st_size))
        self.send_response(200);self.send_header('Content-Length',str(len(body)));self.send_header('Connection','close');self.end_headers();self.wfile.write(body)
server=http.server.ThreadingHTTPServer(('127.0.0.1',0),Handler)
server.socket.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,65536)
tls=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);tls.load_cert_chain(out/'local-ca.pem',out/'local-key.pem')
server.socket=tls.wrap_socket(server.socket,server_side=True)
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
class SmallSend(requests.adapters.HTTPAdapter):
    def init_poolmanager(self,*args,**kwargs):
        kwargs['socket_options']=[(socket.IPPROTO_TCP,socket.TCP_NODELAY,1),(socket.SOL_SOCKET,socket.SO_SNDBUF,4096)]
        return super().init_poolmanager(*args,**kwargs)
session=requests.Session();session.trust_env=False;session.verify=str(out/'local-ca.pem');session.mount('https://',SmallSend())
fake=SimpleNamespace(url=f'https://127.0.0.1:{server.server_port}',token='fixture-only-token',endpoint='fixture')
client=transport.contents(fake,http_session=session);prefix='/content/fixture'
try:
    start=time.time();chain=[]
    try:client.upload(str(source),prefix+'/old_source.tar')
    except Exception as exc:
        current=exc;seen_exc=set()
        while current is not None and id(current) not in seen_exc:
            seen_exc.add(id(current));chain.append(dict(type=type(current).__name__,message=str(current)))
            current=current.__cause__ or current.__context__
    elapsed=time.time()-start
    assert any('write operation timed out' in row['message'] for row in chain),(elapsed,chain)
    wrapped=ConfirmingContents(client,base=prefix,endpoint='fixture',notebook_uuid='fixture',private=out/'confirmation')
    for part in packet['parts']:
        local=out/'packed'/part['name'];wrapped.upload(local,prefix+'/'+part['name'])
        back=out/('readback_'+part['name']);wrapped.download(prefix+'/'+part['name'],back)
        assert back.read_bytes()==local.read_bytes()
    wrapped.upload(out/'packed/SOURCE_PACKET_UPLOAD.json',prefix+'/SOURCE_PACKET_UPLOAD.json')
    wrapped.download(prefix+'/SOURCE_PACKET_UPLOAD.json',out/'manifest_readback.json')
    receipt=materialize(remote)
    assert (remote/'SOURCE_PACKET.tar').read_bytes()==source.read_bytes()
    # An ambiguous execution return is reconciled only by these real GETs.
    wrapped.download(prefix+'/PACKET_REASSEMBLED.json',out/'assembly_receipt.json')
    wrapped.download(prefix+'/SOURCE_PACKET.tar',out/'assembly_source.tar')
    assert (out/'assembly_source.tar').read_bytes()==source.read_bytes()
    try:materialize(remote);raise AssertionError('Second materialization allowed')
    except FileExistsError:pass
    small=out/'small.bin';small.write_bytes(b'closed-write-response-lost')
    wrapped.upload(small,prefix+'/lost.bin');wrapped.download(prefix+'/lost.bin',out/'lost_readback.bin')
    assert (out/'lost_readback.bin').read_bytes()==small.read_bytes() and seen['lost.bin']==1
    try:wrapped.upload(small,prefix+'/corrupt.bin');raise AssertionError('Corrupt uncertain PUT accepted')
    except UploadUnknown:pass
    assert seen['corrupt.bin']==1
    result=dict(status='PASS',tests=5,source_bytes=packet['raw_bytes'],gzip_bytes=packet['gzip_bytes'],parts=len(packet['parts']),
        source_sha256=packet['raw_sha256'],exact_new_root_reassembly=True,installed_SDK_base64=True,TLS_verified_with_local_CA=True,
        slow_receiver_seconds=12,original_timeouts=[5,20],original_write_failure_elapsed=elapsed,original_error_chain=chain,
        fixture_send_buffer=4096,fixture_receive_buffer=65536,PUT_replays=0,compute_dispatches=0,VM=0,
        lost_response_samepath_full_GET_confirmed=True,corrupt_unknown_refused=True,events=events)
    (out/'VERIFICATION.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('events','original_error_chain')}))
finally:session.close();server.shutdown();server.server_close();thread.join()
