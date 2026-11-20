"""One bounded diagnosis of the host -> Drive media-write path.

Two 100-byte resumable-session creations (default TLS and forced TLS 1.2) in the
existing b1 namespace, then at most one tiny PUT for whichever session opens.
No large transfer, no credential creation, no retry of an uncertain upload.
"""
import hashlib
import json
import ssl
import sys
import time
import types
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TRANSPORT = ROOT / 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021'
DRIVE_PRIVATE = ROOT / '.runtime/drive_transport_20261021/private'
PARENT = '1CnEC9iU0jTBs3N4kvNfa7PUC-SujCSTh'

if sys.platform == 'win32':
    _fcntl = types.ModuleType('fcntl')
    _fcntl.LOCK_EX = _fcntl.LOCK_NB = _fcntl.LOCK_UN = 0
    _fcntl.flock = lambda *a, **k: None
    sys.modules['fcntl'] = _fcntl
sys.path.insert(0, str(TRANSPORT))
from drive_transport_models_v2 import DriveAPI, LocalAuth  # noqa: E402


def session(version=None):
    import requests
    from requests.adapters import HTTPAdapter
    s = requests.Session()
    s.trust_env = False
    if version:
        class Adapter(HTTPAdapter):
            def init_poolmanager(self, *args, **kwargs):
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                context.minimum_version = getattr(ssl.TLSVersion, version)
                context.maximum_version = getattr(ssl.TLSVersion, version)
                kwargs['ssl_context'] = context
                return super().init_poolmanager(*args, **kwargs)
        s.mount('https://', Adapter())
    return s


def attempt(label, version):
    auth = LocalAuth(private=DRIVE_PRIVATE)
    api = DriveAPI(auth, session=session(version))
    payload = (label + ' ' + uuid.uuid4().hex).encode()
    row = {'label': label, 'bytes': len(payload), 'started_epoch': time.time()}
    try:
        file_id = api.new_id()
        row['file_id'] = file_id
        response = api.request(
            'POST', 'https://www.googleapis.com/upload/drive/v3/files',
            expected=(200, 201),
            params={'uploadType': 'resumable', 'fields': 'id,name'},
            headers={'X-Upload-Content-Length': str(len(payload)),
                     'X-Upload-Content-Type': 'application/octet-stream'},
            json={'id': file_id, 'name': label + '-' + hashlib.sha256(payload).hexdigest(),
                  'parents': [PARENT],
                  'appProperties': {'doastra_line': 'b1',
                                    'sha256': hashlib.sha256(payload).hexdigest()}})
        location = response.headers.get('Location')
        row['session_status'] = response.status_code
        response.close()
        if not location:
            row['outcome'] = 'NO_LOCATION'
            return row
        put = api.request('PUT', location, expected=(200, 201, 308),
                          headers={'Content-Range': 'bytes 0-%d/%d' % (len(payload) - 1, len(payload)),
                                   'Content-Length': str(len(payload))},
                          data=payload)
        row['put_status'] = put.status_code
        put.close()
        count = api.verify_bytes(file_id, hashlib.sha256(payload).hexdigest(), len(payload))
        row['verified_bytes'] = count
        row['outcome'] = 'MEDIA_WRITE_OK' if count == len(payload) else 'VERIFY_SHORT'
    except BaseException as exc:
        row['outcome'] = 'FAILED'
        row['error_type'] = type(exc).__name__
        row['error'] = str(exc)[:200]
    finally:
        row['finished_epoch'] = time.time()
    return row


def main():
    out = Path(sys.argv[1])
    result = {'mode': 'BOUNDED_MEDIA_WRITE_DIAGNOSIS', 'attempts': []}
    for label, version in (('default_tls', None), ('tls12', 'TLSv1_2')):
        result['attempts'].append(attempt(label, version))
        time.sleep(1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
