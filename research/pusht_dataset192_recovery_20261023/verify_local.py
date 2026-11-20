"""Real localhost responses only; tiny fake payloads, no cloud or native calls."""
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import hashlib
import json
import threading
import time
import uuid

from .download import fetch_once, validate_local_cache, DownloadFailure

ROOT = Path(__file__).resolve().parents[2]
BODY = b'fixture-only-data-' * 128


def run():
    folder = ROOT / '.runtime/pusht_dataset192_recovery_20261023' / ('fixture_' + uuid.uuid4().hex)
    folder.resolve().relative_to((ROOT / '.runtime').resolve())
    folder.mkdir(parents=True)
    counts = {}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_GET(self):
            route = self.path.split('?')[0]
            counts[route] = counts.get(route, 0) + 1
            if self.headers.get('Authorization') != 'Bearer fixture-only-token':
                self.send_error(401); return
            if route == '/denied':
                self.send_response(403); self.send_header('Content-Length', '0'); self.end_headers(); return
            body = BODY if route != '/bad' else b'x' * len(BODY)
            self.send_response(200); self.send_header('Content-Length', str(len(body))); self.end_headers()
            if route == '/slow':
                self.wfile.write(body[:32]); self.wfile.flush(); time.sleep(.25)
                try: self.wfile.write(body[32:])
                except (BrokenPipeError, ConnectionResetError): pass
            else:
                self.wfile.write(body)
    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    class Auth:
        def __init__(self, path): self.path = path
        def bearer(self): return 'fixture-only-token', None
    reference = dict(root=2036103063, ordinal=73, file_id='fixture-object-73',
                     bytes=len(BODY), sha256=hashlib.sha256(BODY).hexdigest())
    cases = []
    try:
        for name, route, expiry in [('valid', '/ok', time.time()+3600),
                ('read_timeout', '/slow', time.time()+3600),
                ('token_expired', '/expired', time.time()-1),
                ('http_denied', '/denied', time.time()+3600),
                ('hash_bad', '/bad', time.time()+3600)]:
            token = folder / (name + '_fake_access.json')
            token.write_text(json.dumps(dict(access_token='fixture-only-token', expires_at_epoch=expiry)), encoding='utf8')
            attempt = folder / name
            try:
                result = fetch_once(reference, attempt, Auth(token), timeout=(1, .08),
                    _fixture_url='http://127.0.0.1:' + str(server.server_port) + route)
            except DownloadFailure:
                result = json.loads((attempt / 'RESULT.json').read_text(encoding='utf8'))
            if name == 'valid':
                validate_local_cache(attempt/'RESULT.json')
                raw = attempt/'raw.tar'; raw.rename(attempt/'withheld.bin')
                try: validate_local_cache(attempt/'RESULT.json')
                except ValueError: pass
                else: raise ValueError('Receipt without real cache was accepted')
                (attempt/'withheld.bin').rename(raw)
                if result['status'] != 'FULL_BYTES_VERIFIED_LOCAL_ONLY': raise ValueError('Valid fixture failed')
            else:
                expected = dict(read_timeout='IO_EXCEPTION', token_expired='ACCESS_RESERVE_NOT_AVAILABLE',
                    http_denied='HTTP_403', hash_bad='LENGTH_OR_SHA256_MISMATCH')[name]
                if result['failure_code'] != expected or result['status'] != 'FAILED_NOT_REUSABLE_AS_COMPLETE':
                    raise ValueError('Failure not correctly preserved: '+name)
                if (attempt/'raw.tar').exists(): raise ValueError('Failed bytes promoted to complete')
                if not (attempt/'ERROR_TRACE_PRIVATE.txt').is_file(): raise ValueError('Original failure trace missing')
                if 'fixture-only-token' in (attempt/'ERROR_TRACE_PRIVATE.txt').read_text(encoding='utf8'):
                    raise ValueError('Token leaked to error evidence')
            if counts.get(route, 0) != (0 if name == 'token_expired' else 1):
                raise ValueError('Request repeated or expired token sent')
            cases.append(dict(name=name, result=result['status'], phase=result['phase'],
                http_status=result['http_status'], request_count=result['request_count']))
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)
    report = dict(status='FIVE_LOCAL_DOWNLOAD_CASES_AND_CACHE_ABSENCE_PASS',
        cases=cases, receipt_without_cache_refused=True, fixture_bytes=len(BODY),
        actual_cloud_reads=0, actual_VM=0, actual_native_calls=0, training_updates=0,
        scientific_data_admitted=False, range_resume_implemented=False,
        automatic_GET_retry_implemented=False, live_renewal_implemented=False,
        fixture_directory=str(folder), source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(__file__).parent.glob('*.py')})
    out = ROOT / 'reports/pusht_dataset192_recovery_20261023'; out.mkdir(exist_ok=True)
    (out/'LOCAL_DOWNLOAD_VERIFICATION.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__': run()
