"""Trusted delayed TLS handshake reproducer, using only fake local OAuth data."""
from datetime import datetime,timezone,timedelta
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
import shutil
import ssl
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from cryptography import x509
from cryptography.hazmat.primitives import hashes,serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
import requests
import windows_tls_route_v1 as module

PRIVATE=Path(__file__).resolve().parents[3]/'reports/colab_maintenance_20261021/storage/.private'


class RouteTLS(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='tls_route_fixture_',dir=PRIVATE))
        self.addCleanup(self.cleanup)
        key=rsa.generate_private_key(public_exponent=65537,key_size=2048)
        name=x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'S local fixture')])
        now=datetime.now(timezone.utc)
        cert=(x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
              .serial_number(x509.random_serial_number()).not_valid_before(now-timedelta(minutes=1))
              .not_valid_after(now+timedelta(hours=1))
              .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]),False)
              .add_extension(x509.BasicConstraints(ca=True,path_length=None),True).sign(key,hashes.SHA256()))
        self.cert=self.root/'local-ca.pem';self.key=self.root/'local-key.pem'
        self.cert.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        self.key.write_bytes(key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.TraditionalOpenSSL,serialization.NoEncryption()))

    def cleanup(self):
        p=self.root.resolve();p.relative_to(PRIVATE.resolve())
        if not p.name.startswith('tls_route_fixture_'):raise ValueError('Unexpected fixture cleanup path')
        shutil.rmtree(p)

    def server(self,delay):
        outer=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                server.posts+=1
                raw=json.dumps(dict(access_token='fixture-only',expires_in=3600)).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);ctx.load_cert_chain(self.cert,self.key)
        class DelayedTLS(ThreadingHTTPServer):
            daemon_threads=True
            def get_request(self):
                sock,addr=super().get_request()
                time.sleep(delay)
                try:return ctx.wrap_socket(sock,server_side=True),addr
                except OSError:sock.close();raise
        server=DelayedTLS(('127.0.0.1',0),Handler);server.posts=0
        thread=threading.Thread(target=server.serve_forever);thread.start()
        def close():server.shutdown();server.server_close();thread.join(timeout=10)
        self.addCleanup(close)
        return server,'https://127.0.0.1:'+str(server.server_address[1])+'/token'

    def session(self,connect,trust=True):
        with patch.object(module.requests.utils,'get_environ_proxies',return_value={}):
            session=module.make_session(route_mode='DIRECT',connect_seconds=connect)
        session.verify=str(self.cert) if trust else True
        self.addCleanup(session.close);return session

    def test_delayed_trusted_handshake_fails_at5_and_succeeds_at10(self):
        old,url=self.server(6)
        with self.assertRaises(requests.exceptions.ReadTimeout):
            self.session(5).post(url,data={'client_id':'fixture','refresh_token':'fixture'})
        self.assertEqual(old.posts,0)
        new,url=self.server(6)
        response=self.session(10).post(url,data={'client_id':'fixture','refresh_token':'fixture'})
        self.assertEqual(response.status_code,200);self.assertEqual(new.posts,1)
        response.close()

    def test_untrusted_certificate_still_refused(self):
        server,url=self.server(0)
        with self.assertRaises(requests.exceptions.SSLError):
            self.session(10,trust=False).post(url,data={'client_id':'fixture'})
        self.assertEqual(server.posts,0)

    def test_explicit_route_never_silently_switches(self):
        self.assertEqual(module.resolve_route({},'DIRECT'),({},'DIRECT_WHEN_NO_SYSTEM_PROXY'))
        with self.assertRaises(ValueError):module.resolve_route({},'EXISTING_LOOPBACK_PROXY')
        with self.assertRaises(ValueError):module.resolve_route({'https':'http://127.0.0.1:1094'},'DIRECT')
        with self.assertRaises(ValueError):module.resolve_route({'https':'http://foreign.invalid:8080'})
        self.assertEqual(module.resolve_route({'https':'http://127.0.0.1:1094'})[1],'EXISTING_USER_LOOPBACK_PER_SESSION')


if __name__=='__main__':unittest.main()
