"""S-owned Windows export from the existing local Drive master, without login.

One existing OAuth refresh at most; per-session existing user proxy only. Master
stays at its original private path. No VM, namespace, SDK auth or global edits.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import ipaddress
import json
import os
from pathlib import Path
import time
import traceback
from urllib.parse import urlsplit
import uuid

ROOT = Path(__file__).resolve().parents[3]
PRIVATE = ROOT/'.runtime/drive_transport_20261021/private'
REPORT = ROOT/'reports/colab_maintenance_20261021/storage'
SCOPES = {'https://www.googleapis.com/auth/drive.readonly',
          'https://www.googleapis.com/auth/drive.file'}


def sha(data): return hashlib.sha256(data).hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.pending')
    with tmp.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def error_types(error):
    result, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error)); result.append(type(error).__name__)
        error = error.__cause__ or error.__context__
    return result


def export(target, audit_path, minimum=3500, *, cached_only=False):
    if os.name != 'nt': raise ValueError('Existing native Windows Python required')
    target = Path(target).resolve()
    allowed = {ROOT/'.runtime/pusht_min_train_20261021/private/bootstrap_access.json',
               PRIVATE/'short/access-b1.json', PRIVATE/'short/access-mx01.json',
               PRIVATE/'short/access-can.json', PRIVATE/'short/access-act_time.json',
               PRIVATE/'short/access-smolvla.json'}
    if target not in {p.resolve() for p in allowed}:
        raise ValueError('Only specifically requested private access targets allowed')
    if not target.parent.is_dir() or not 120 <= minimum <= 3500:
        raise ValueError('Verified existing private directory and actual validity required')
    if Path(audit_path).exists(): raise FileExistsError('Preserve original export attempt')
    audit = dict(schema='doastra.storage.windows_access_export.v1',
        observed_at_utc=datetime.now(timezone.utc).isoformat(),
        target=target.relative_to(ROOT).as_posix(), stage='LOCK_EXISTING_MASTER',
        status='NOT_COMPLETED', OAuth_refresh_POSTs=0, login_attempts=0,
        global_proxy_changes=0, VM_calls=0, master_copied=False,
        cached_only=cached_only)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong,
                       ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
    create.restype = ctypes.c_void_p
    handle = create(str(PRIVATE/'auth.lock'), 0x80000000|0x40000000, 0, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        audit.update(error_type='ExistingMasterLockUnavailable', winerror=ctypes.get_last_error())
        save(audit_path, audit); return audit
    try:
        import requests
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
        audit['stage'] = 'READ_EXISTING_MASTER'
        master = PRIVATE/'token.json'; before = master.read_bytes()
        info = json.loads(before)
        if set(info.get('scopes', [])) != SCOPES or info.get('token_uri') != 'https://oauth2.googleapis.com/token':
            raise ValueError('Existing master scope/provider identity mismatch')
        creds = Credentials.from_authorized_user_info(info)
        audit['master_before'] = dict(bytes=len(before), sha256=sha(before))
        audit['stage'] = 'BIND_EXISTING_WINDOWS_PROXY_SESSION'
        proxies = requests.utils.get_environ_proxies(info['token_uri'])
        proxy = proxies.get('https') or proxies.get('all')
        parsed = urlsplit(proxy or '')
        host = parsed.hostname or ''
        loopback = host=='localhost'
        if not loopback:
            try: loopback = ipaddress.ip_address(host).is_loopback
            except ValueError: pass
        if not loopback or parsed.scheme not in ('http','https') or not parsed.port:
            raise ValueError('Explicit existing loopback user proxy required')
        class BoundedSession(requests.Session):
            def request(self, method, url, **kwargs):
                kwargs['timeout'] = (5,20)
                return super().request(method, url, **kwargs)
        session = BoundedSession()
        session.trust_env = False
        session.proxies = {'http':proxy, 'https':proxy}
        session.verify = os.environ.get('REQUESTS_CA_BUNDLE') or os.environ.get('CURL_CA_BUNDLE') or True
        request = Request(session=session)
        def one_refresh(*args, **kwargs):
            if audit['OAuth_refresh_POSTs'] != 0:
                raise RuntimeError('NO_AUTOMATIC_OAUTH_POST_RETRY')
            method = kwargs.get('method', args[1] if len(args)>1 else 'GET')
            url = kwargs.get('url', args[0] if args else '')
            if method.upper()!='POST' or url!='https://oauth2.googleapis.com/token':
                raise ValueError('Only existing OAuth refresh endpoint allowed')
            audit['OAuth_refresh_POSTs'] += 1
            return request(*args, **kwargs)
        audit['stage'] = 'EXISTING_OAUTH_REFRESH'
        # Reuse an actually valid cached grant for another explicitly requested
        # line; otherwise refresh once. Never call SDK login fallback.
        cached_expiry = creds.expiry
        if cached_expiry is not None and cached_expiry.tzinfo is None:
            cached_expiry = cached_expiry.replace(tzinfo=timezone.utc)
        if not (creds.valid and cached_expiry is not None and
                cached_expiry.timestamp() > time.time()+minimum):
            if cached_only:
                raise ValueError('VALID_CACHED_GRANT_REQUIRED_NO_MASTER_WRITE')
            creds.refresh(one_refresh)
        expiry = creds.expiry
        if expiry.tzinfo is None: expiry = expiry.replace(tzinfo=timezone.utc)
        actual = min(expiry.timestamp(), time.time()+3600)
        if actual <= time.time()+minimum:
            raise ValueError('Actual OAuth expiry cannot meet requested bounded validity')
        audit['stage'] = 'SAVE_SAME_MASTER_AND_REQUESTED_ACCESS_ONLY'
        if audit['OAuth_refresh_POSTs']:
            save(master, json.loads(creds.to_json()))
        value = dict(access_token=creds.token, expires_at_epoch=actual, scopes=sorted(SCOPES))
        save(target, value)
        readback = json.loads(target.read_bytes())
        if set(readback)!= {'access_token','expires_at_epoch','scopes'} or readback!=value:
            raise ValueError('Actual private access-only readback differs')
        audit['stage'] = 'PROVIDER_ENVIRONMENT_METADATA_GET'
        source = ROOT/'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport_models_v2.py'
        if sha(source.read_bytes())!='442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1':
            raise ValueError('Frozen existing read-only API source changed')
        spec = importlib.util.spec_from_file_location('windows_existing_drive', source)
        tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
        # Can's specific existing environment is distinct from the shared ACT
        # wheelhouse; keep this metadata proof bound to the requested line.
        if target.name=='access-smolvla.json':
            file_id, expected_bytes = '1HepwMKKpcJk7-xKoxdQ-q1o9Rie0Hpvv', None
        else:
            file_id, expected_bytes = (('1SvlDOlx1gJMox31Ab_z_-EwqohOJpipr',365117440)
                if target.name=='access-can.json' else ('1ZJxTRmFnhkAkw4JtKOIc4VF9VuX4G0Us',4531578880))
        meta = tr.DriveAPI(tr.ShortAuth(target), session=session).metadata(file_id)
        if expected_bytes is None:
            if (meta.get('mimeType')!='application/vnd.google-apps.folder' or
                    meta.get('appProperties',{}).get('doastra_line')!='smolvla'):
                raise ValueError('Existing Smol namespace metadata differs')
        elif int(meta.get('size',-1)) != expected_bytes:
            raise ValueError('Existing provider environment metadata differs')
        audit.update(status='ACCESS_ONLY_EXPORTED_ACTUAL_PROVIDER_METADATA_PASS', stage='COMPLETE',
            expires_at_epoch=actual, target_bytes=target.stat().st_size,
            target_sha256=sha(target.read_bytes()), provider_metadata_GET=True,
            master_file_written=bool(audit['OAuth_refresh_POSTs']),
            provider_metadata_file_id=file_id,provider_metadata_bytes=expected_bytes,
            actual_proxy_context='EXISTING_USER_LOOPBACK_PER_SESSION',
            completed_at_utc=datetime.now(timezone.utc).isoformat())
        session.close()
    except Exception as error:
        data = traceback.format_exc().encode()
        private_error = REPORT/'.private'/('windows_export_error_'+uuid.uuid4().hex+'.txt')
        with private_error.open('xb') as stream: stream.write(data); stream.flush(); os.fsync(stream.fileno())
        audit.update(error_types=error_types(error), private_error_sha256=sha(data),
                     private_error_bytes=len(data), private_error_name=private_error.name)
        for arg in getattr(error,'args', ()):
            if isinstance(arg,dict) and arg.get('error') in {'invalid_grant','invalid_client',
                    'invalid_scope','access_denied','unauthorized_client','temporarily_unavailable'}:
                audit['oauth_error_enum'] = arg['error']
    finally:
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel.CloseHandle(handle)
        save(audit_path, audit)
    return audit


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target', type=Path, required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--minimum-valid-seconds', type=int, default=3500)
    p.add_argument('--cached-only', action='store_true')
    a = p.parse_args(); result = export(a.target,a.audit,a.minimum_valid_seconds,cached_only=a.cached_only)
    print(json.dumps(result)); raise SystemExit(0 if result['status'].endswith('_PASS') else 1)
