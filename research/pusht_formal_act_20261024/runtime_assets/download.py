"""Bounded GET-only recovery for immutable DATA192 objects.

Partial bytes are local to this invocation. Only full size and SHA commits a
cache receipt. No allocation, PUT, compute dispatch or credential refresh here.
"""
from pathlib import Path
import hashlib
import json
import os
import re
import time
import traceback
from urllib.parse import urlsplit

import requests

POLICY = dict(max_attempts=3, connect_timeout=10, read_timeout=90,
              object_seconds=480, save_reserve=600, backoff_seconds=[1, 3])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.pending')
    with tmp.open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


class DownloadFailure(RuntimeError):
    pass


def refuse(code):
    raise DownloadFailure(code)


def safe_trace(exc, token):
    trace = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    if token:
        trace = trace.replace(token, '[REDACTED_TOKEN]')
    trace = re.sub(r'https?://[^\s\"\)]+', '[REDACTED_URL]', trace)
    chain = []; seen = set(); current = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current)); chain.append(type(current).__name__)
        current = current.__cause__ or current.__context__
    return dict(trace=trace, exception_chain=chain)


def fetch(reference, directory, access_path, *, policy=None, lease_expiry=None,
          stop_path=None, fixture_url=None):
    """Called only after caller's confirmed complete-object credential boundary."""
    p = dict(POLICY if policy is None else policy)
    if set(p) != set(POLICY) or not 1 <= p['max_attempts'] <= 3:
        raise ValueError('Explicit bounded GET policy required')
    if (len(p['backoff_seconds']) < p['max_attempts'] - 1 or
            any(not isinstance(v, (float, int)) or not 0 < v <= POLICY[k]
                for k, v in p.items() if k not in ('backoff_seconds', 'max_attempts')) or
            any(not 0 <= v <= 3 for v in p['backoff_seconds'])):
        raise ValueError('Invalid transport bounds')
    identity = {k: reference[k] for k in ('root', 'ordinal', 'file_id', 'bytes', 'sha256')}
    if (not re.fullmatch(r'[A-Za-z0-9_-]{1,160}', str(identity['file_id'])) or
            type(identity['bytes']) is not int or identity['bytes'] <= 0 or
            not re.fullmatch('[0-9a-f]{64}', identity['sha256'])):
        raise ValueError('Invalid immutable object identity')
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    pending = directory / 'raw.pending'; target = directory / 'raw.tar'
    started = time.time(); deadline = started + p['object_seconds']
    access_bytes = Path(access_path).read_bytes(); access = json.loads(access_bytes)
    token = access.get('access_token', '')
    state = dict(identity=identity, policy=p, started_epoch=started,
                 credential_expiry=access.get('expires_at_epoch'),
                 access_sha256=hashlib.sha256(access_bytes).hexdigest(),
                 provider_lease_expiry=lease_expiry, method='GET', attempts=[],
                 bytes_read=0, phase='PRE_REQUEST', cache_reusable=False)
    save(directory / 'INTENT.json', state)
    session = requests.Session(); response = None; validator = None
    url = 'https://www.googleapis.com/drive/v3/files/' + identity['file_id']
    try:
        if set(access) != {'access_token', 'expires_at_epoch', 'scopes'} or not token:
            refuse('ACCESS_ONLY_SCHEMA_REQUIRED')
        if fixture_url:
            u = urlsplit(fixture_url)
            if token != 'fixture-only-token' or u.scheme != 'http' or u.hostname != '127.0.0.1' or u.username or u.password:
                refuse('FIXTURE_LOOPBACK_ONLY')
            url = fixture_url; session.trust_env = False
        def guard():
            if stop_path and Path(stop_path).exists(): refuse('OWNER_STOP')
            now = time.time()
            if now >= deadline: refuse('OBJECT_DEADLINE')
            if now + p['save_reserve'] >= access['expires_at_epoch']: refuse('ACCESS_RESERVE')
            if lease_expiry is not None and now + p['save_reserve'] >= lease_expiry: refuse('LEASE_RESERVE')
            if Path(access_path).read_bytes() != access_bytes: refuse('ACCESS_CHANGED_IN_FLIGHT')
        for attempt in range(p['max_attempts']):
            guard()
            offset = pending.stat().st_size if pending.exists() else 0
            prefix_sha = sha(pending) if offset else None
            row = dict(attempt=attempt + 1, offset=offset, prefix_sha256=prefix_sha,
                       phase='REQUEST_HEADERS', http_status=None, bytes_read=offset,
                       started_epoch=time.time())
            state['attempts'].append(row)
            headers = {'Authorization': 'Bearer ' + token, 'Accept-Encoding': 'identity', 'Cache-Control': 'no-cache'}
            if offset:
                headers['Range'] = 'bytes=' + str(offset) + '-'
                if validator: headers['If-Range'] = validator
            try:
                remaining = min(deadline, access['expires_at_epoch'] - p['save_reserve']) - time.time()
                response = session.get(url, params={'alt': 'media'}, headers=headers,
                    timeout=(min(p['connect_timeout'], remaining), min(p['read_timeout'], remaining)),
                    allow_redirects=False, stream=True)
                row.update(http_status=response.status_code,
                           content_length=response.headers.get('Content-Length'),
                           content_range=response.headers.get('Content-Range'))
                if response.status_code in (408, 429, 500, 502, 503, 504):
                    raise requests.exceptions.ConnectionError('TRANSIENT_HTTP_' + str(response.status_code))
                if response.status_code not in (200, 206): refuse('HTTP_' + str(response.status_code))
                if response.headers.get('Content-Encoding', 'identity') != 'identity': refuse('ENCODING_CHANGED')
                etag = response.headers.get('ETag')
                if validator and etag and validator != etag: refuse('OBJECT_VALIDATOR_CHANGED')
                if etag and not etag.startswith('W/'): validator = etag
                if offset:
                    if response.status_code != 206: refuse('RANGE_NOT_HONORED')
                    expected = f"bytes {offset}-{identity['bytes'] - 1}/{identity['bytes']}"
                    if response.headers.get('Content-Range') != expected: refuse('CONTENT_RANGE_MISMATCH')
                    if pending.stat().st_size != offset or sha(pending) != prefix_sha: refuse('PARTIAL_CHANGED')
                elif response.status_code != 200: refuse('UNSOLICITED_PARTIAL')
                length = response.headers.get('Content-Length')
                if length is not None and (not length.isdigit() or int(length) != identity['bytes'] - offset):
                    refuse('RESPONSE_LENGTH_MISMATCH')
                row['phase'] = 'READ_BODY'
                with pending.open('ab' if offset else 'xb') as f:
                    try:
                        for block in response.iter_content(64 * 1024):
                            guard()
                            if not block: continue
                            if row['bytes_read'] + len(block) > identity['bytes']: refuse('SIZE_EXCEEDED')
                            f.write(block); row['bytes_read'] += len(block)
                    finally:
                        f.flush(); os.fsync(f.fileno())
                if row['bytes_read'] < identity['bytes']:
                    raise requests.exceptions.ChunkedEncodingError('TRUNCATED_BODY')
                row['phase'] = 'VERIFY_FULL_SHA'
                if sha(pending) != identity['sha256']: refuse('SHA256_MISMATCH')
                guard(); os.replace(pending, target)
                row.update(phase='COMPLETE', completed_epoch=time.time())
                state.update(status='FULL_BYTES_VERIFIED_LOCAL_ONLY', phase='COMPLETE',
                             bytes_read=identity['bytes'], cache_reusable=True,
                             local_path=str(target.resolve()), completed_epoch=time.time())
                save(directory / 'RESULT.json', state)
                return state
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                    requests.exceptions.ChunkedEncodingError) as exc:
                row.update(safe_trace(exc, token)); row['completed_epoch'] = time.time()
                save(directory / ('ATTEMPT_' + str(attempt + 1) + '.json'), row)
                # TLS verification failures are not transient network recovery.
                if isinstance(exc, requests.exceptions.SSLError): refuse('TLS_ERROR')
                if attempt + 1 == p['max_attempts']: refuse('GET_ATTEMPTS_EXHAUSTED')
                guard(); time.sleep(p['backoff_seconds'][attempt])
            finally:
                if response is not None: response.close(); response = None
        refuse('GET_ATTEMPTS_EXHAUSTED')
    except Exception as exc:
        state.update(status='FAILED_NOT_COMPLETE', phase=state['attempts'][-1]['phase'] if state['attempts'] else 'PRE_REQUEST',
                     failure_code=str(exc) if isinstance(exc, DownloadFailure) else type(exc).__name__,
                     bytes_read=pending.stat().st_size if pending.exists() else 0,
                     completed_epoch=time.time(), **safe_trace(exc, token))
        save(directory / 'RESULT.json', state)
        raise DownloadFailure(state['failure_code']) from None
    finally:
        session.close()


def verified_cache(receipt):
    receipt = Path(receipt); value = json.loads(receipt.read_bytes()); p = receipt.parent / 'raw.tar'
    if (value['status'] != 'FULL_BYTES_VERIFIED_LOCAL_ONLY' or not p.is_file() or p.is_symlink() or
            str(p.resolve()) != value['local_path'] or p.stat().st_size != value['identity']['bytes'] or
            sha(p) != value['identity']['sha256']):
        refuse('ACTUAL_CACHE_BYTES_REQUIRED')
    return p
