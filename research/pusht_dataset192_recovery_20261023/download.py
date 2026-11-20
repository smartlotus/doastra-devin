"""One bounded read with preserved evidence; no automatic request replay.

A caller may propose a later same-object GET after inspecting the failed receipt.
This module never renews credentials, opens a VM, retries a request, or publishes
a progress count as evidence of a reusable cache.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import time
import traceback

import requests


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


class DownloadFailure(RuntimeError):
    pass


def fetch_once(reference, directory, auth, *, timeout=(10, 30), reserve=600,
               provider_lease_expiry=None, _fixture_url=None):
    """Keep immutable evidence for exactly one new download attempt.

    auth is the existing short-auth object: bearer() and path. Production uses
    only Google Drive. The localhost seam accepts only the literal fixture token.
    The attempt directory must not already exist, even after a failed attempt.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    identity = {key: reference[key] for key in ('root', 'ordinal', 'file_id', 'bytes', 'sha256')}
    if (not re.fullmatch(r'[A-Za-z0-9_-]{1,160}', identity['file_id'])
            or type(identity['bytes']) is not int or identity['bytes'] <= 0
            or not re.fullmatch(r'[0-9a-f]{64}', identity['sha256'])):
        raise ValueError('Invalid immutable source identity')
    pending = directory / 'raw.tar.pending'
    target = directory / 'raw.tar'
    state = dict(identity=identity, method='GET', phase='PRE_REQUEST',
                 timeout_seconds=list(timeout), provider_lease_expiry=provider_lease_expiry,
                 provider_lease_known=provider_lease_expiry is not None,
                 http_status=None, content_length=None, bytes_read=0,
                 request_count=0, started_epoch=time.time(),
                 credential_expiry=None, refresh_POSTs=0, retry_performed=False)
    write(directory / 'INTENT.json', state)
    session = None; response = None
    try:
        access = json.loads(Path(auth.path).read_text(encoding='utf8'))
        state['credential_expiry'] = access['expires_at_epoch']
        if access['expires_at_epoch'] <= time.time() + reserve:
            state['failure_code'] = 'ACCESS_RESERVE_NOT_AVAILABLE'
            raise DownloadFailure('Access reserve unavailable before GET')
        token, _ = auth.bearer()
        url = 'https://www.googleapis.com/drive/v3/files/' + identity['file_id']
        if _fixture_url is not None:
            from urllib.parse import urlsplit
            parsed = urlsplit(_fixture_url)
            if (token != 'fixture-only-token' or parsed.scheme != 'http'
                    or parsed.hostname != '127.0.0.1' or parsed.username or parsed.password):
                raise ValueError('Local fixture requires a fake token and loopback HTTP')
            url = _fixture_url
        session = requests.Session()
        if _fixture_url is not None:
            session.trust_env = False
        # Use the current environment's configured route; never disable TLS.
        state['phase'] = 'REQUEST_HEADERS'; state['request_count'] = 1
        response = session.get(url, params={'alt': 'media'},
            headers={'Authorization': 'Bearer ' + token, 'Cache-Control': 'no-cache'},
            timeout=timeout, allow_redirects=False, stream=True)
        state['http_status'] = response.status_code
        state['content_length'] = response.headers.get('Content-Length')
        if response.status_code != 200:
            state['failure_code'] = 'HTTP_' + str(response.status_code)
            raise DownloadFailure('HTTP response refused')
        state['phase'] = 'READ_BODY'
        with pending.open('xb') as stream:
            for block in response.iter_content(64 * 1024):
                if not block:
                    continue
                stream.write(block); state['bytes_read'] += len(block)
                if state['bytes_read'] > identity['bytes']:
                    state['failure_code'] = 'EXPECTED_SIZE_EXCEEDED'
                    raise DownloadFailure('Expected byte count exceeded')
            stream.flush(); os.fsync(stream.fileno())
        state['phase'] = 'VERIFY_LENGTH_SHA256'
        state['actual_sha256'] = sha(pending)
        if (state['bytes_read'] != identity['bytes']
                or state['actual_sha256'] != identity['sha256']):
            state['failure_code'] = 'LENGTH_OR_SHA256_MISMATCH'
            raise DownloadFailure('Original object integrity differs')
        os.replace(pending, target)
        state.update(status='FULL_BYTES_VERIFIED_LOCAL_ONLY', phase='COMPLETE',
                     local_path=str(target.resolve()), completed_epoch=time.time())
        write(directory / 'RESULT.json', state)
        return state
    except Exception as exc:
        # Persist a complete private traceback without auth values or raw URLs.
        trace = traceback.format_exc()
        if 'access' in locals():
            secret = access.get('access_token')
            if secret: trace = trace.replace(secret, '[REDACTED_TOKEN]')
        trace = re.sub(r'https?://[^\s\"\)]+', '[REDACTED_URL]', trace)
        private = directory / 'ERROR_TRACE_PRIVATE.txt'
        with private.open('x', encoding='utf8') as stream:
            stream.write(trace); stream.flush(); os.fsync(stream.fileno())
        classes = []; seen = set(); current = exc
        while current is not None and id(current) not in seen:
            seen.add(id(current)); classes.append(type(current).__name__)
            current = current.__cause__ or current.__context__
        state.update(status='FAILED_NOT_REUSABLE_AS_COMPLETE', error_chain_types=classes,
                     failure_code=state.get('failure_code', 'IO_EXCEPTION'),
                     partial_file_bytes=pending.stat().st_size if pending.exists() else 0,
                     private_trace_sha256=sha(private), completed_epoch=time.time(),
                     cache_reusable=False)
        write(directory / 'RESULT.json', state)
        raise DownloadFailure(state['failure_code']) from None
    finally:
        if response is not None: response.close()
        if session is not None: session.close()


def validate_local_cache(receipt_path):
    """Only live, complete same-object bytes can be reused; receipt alone fails."""
    receipt_path = Path(receipt_path)
    value = json.loads(receipt_path.read_text(encoding='utf8'))
    if value['status'] != 'FULL_BYTES_VERIFIED_LOCAL_ONLY':
        raise ValueError('Failed or partial input cannot be reused')
    target = receipt_path.parent / 'raw.tar'
    if (not target.is_file() or target.is_symlink()
            or str(target.resolve()) != value['local_path']
            or target.stat().st_size != value['identity']['bytes']
            or sha(target) != value['identity']['sha256']):
        raise ValueError('Actual verified cache bytes absent or changed')
    return target
