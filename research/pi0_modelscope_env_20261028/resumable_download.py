"""Bounded, SHA-pinned artifact cache; never discard a failed partial automatically."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import Request

try:
    from .https_transport import open_direct
except ImportError:
    from https_transport import open_direct

FLOOR = 3 * 1024**3
# ModelScope mirror commit; its model.safetensors equals Hugging Face revision
# 6e245399ad403ccf02b8112b73cfdc2633068f38 byte for byte (size + SHA-256).
PI0_BASE_REVISION = '28c2fce214fd3fedbf0691bb1023705578460968'
PI0_BASE_HF_REVISION = '6e245399ad403ccf02b8112b73cfdc2633068f38'
PI0_BASE_SIZE = 14005618584
PI0_BASE_SHA256 = '8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303'


def download_pi0_base(url, destination, **budgets):
    """Caller supplies the verified ModelScope mirror URL; never latest or HF host."""
    parsed = urlsplit(url)
    if parsed.hostname not in {'modelscope.cn', 'www.modelscope.cn'} or '/lerobot/pi0_base/' not in parsed.path or PI0_BASE_REVISION not in url:
        raise ValueError('Exact ModelScope Pi0 base revision URL required')
    return download(url, destination, expected_sha256=PI0_BASE_SHA256,
                    expected_size=PI0_BASE_SIZE, **budgets)


def _url(url):
    parsed = urlsplit(url)
    if parsed.scheme not in {'https', 'http'} or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ValueError('Credential-free HTTPS URL required')
    if parsed.scheme == 'http' and parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}:
        raise ValueError('HTTP allowed only for loopback tests')


def _write_json(path, value):
    fd, name = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def _sha256(path, chunk_size=1024*1024):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, destination, *, expected_sha256, expected_size=None,
             timeout=15.0, chunk_size=1024*1024, max_seconds=300.0,
             max_bytes=16*1024**3, reserve_bytes=FLOOR):
    """One attempt, no automatic retries. Use an outer process cap for DNS hangs.

    Deadline is checked between reads (read1 avoids waiting for a whole chunk).
    Remaining bytes and free disk are bounded. SHA is mandatory even for reuse.
    ProxyHandler({}) bypasses application proxy settings, not OS/VPN routing.
    """
    _url(url)
    if not isinstance(expected_sha256, str) or not re.fullmatch('[a-fA-F0-9]{64}', expected_sha256):
        raise ValueError('Reviewed SHA-256 required')
    if min(timeout, max_seconds, chunk_size, max_bytes) <= 0 or reserve_bytes < FLOOR:
        raise ValueError('Positive bounds and at least 3GiB reserve required')
    if expected_size is not None and (type(expected_size) is not int or not 0 < expected_size <= max_bytes):
        raise ValueError('Expected size outside byte budget')
    expected_sha256 = expected_sha256.lower()
    destination = Path(destination).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.partial')
    metadata = partial.with_name(partial.name + '.json')
    lock = destination.with_name(destination.name + '.lock')
    for path in (destination, partial, metadata, lock):
        if path.is_symlink():
            raise ValueError('Symlink cache member refused')
    # Exclusive ownership: never remove a pre-existing lock by age or PID alone.
    with lock.open('x', encoding='utf-8') as stream:
        json.dump({'pid': os.getpid(), 'created_unix': time.time()}, stream)
    try:
        return _download_locked(url, destination, partial, metadata, expected_sha256,
                                expected_size, timeout, chunk_size, max_seconds,
                                max_bytes, reserve_bytes)
    finally:
        lock.unlink()


def _download_locked(url, destination, partial, metadata, sha, size, timeout,
                     chunk_size, max_seconds, max_bytes, reserve):
    identity = {'expected_sha256': sha, 'expected_size': size,
                'url_sha256': hashlib.sha256(url.encode()).hexdigest()}
    started = time.monotonic()
    def checked(path):
        count = path.stat().st_size
        if count > max_bytes or (size is not None and count != size) or _sha256(path, chunk_size) != sha:
            raise IOError('Size/hash mismatch; existing bytes retained')
        return count

    if destination.exists():
        return {'status': 'already_verified', 'path': str(destination),
                'bytes': checked(destination), 'sha256': sha}
    offset = partial.stat().st_size if partial.exists() else 0
    prior = json.loads(metadata.read_text(encoding='utf-8')) if metadata.exists() else {}
    if partial.exists() and any(prior.get(k) != v for k, v in identity.items()):
        raise ValueError('Partial identity absent/different; preserve it and use a new cache entry')
    # Complete partials (including crash between download and rename) need no 416 request.
    if offset and ((size is not None and offset == size) or (size is None and _sha256(partial) == sha)):
        checked(partial)
        os.replace(partial, destination)
        receipt = dict(prior, status='complete', path=str(destination), bytes=offset, sha256=sha)
        _write_json(destination.with_name(destination.name + '.json'), receipt)
        metadata.unlink(missing_ok=True)
        return receipt
    if offset >= (size if size is not None else max_bytes):
        raise ValueError('Partial exceeds expected/budget size; retained')
    if shutil.disk_usage(destination.parent).free < reserve + (size-offset if size is not None else chunk_size):
        raise OSError('Insufficient free disk including reserve; no cleanup')
    headers = {'Accept-Encoding': 'identity', 'User-Agent': 'pi0-amd-resumable/2'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
        if prior.get('etag') and not prior['etag'].startswith('W/'):
            headers['If-Range'] = prior['etag']
    # No automatic restart if Range is ignored, validator changes, or 416 occurs.
    with open_direct(Request(url, headers=headers), timeout=min(timeout, max_seconds)) as response:
        _url(response.geturl())
        status, etag = response.status, response.headers.get('ETag')
        cr = response.headers.get('Content-Range')
        if response.headers.get('Content-Encoding', 'identity') != 'identity':
            raise IOError('Encoded response refused')
        if offset:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', cr or '')
            if status != 206 or not match or int(match[1]) != offset:
                raise IOError('Server did not honor exact Range; partial retained')
            total = int(match[3])
            if int(match[2]) != total-1 or total <= offset:
                raise IOError('Invalid Content-Range; partial retained')
            if prior.get('etag') and etag != prior['etag']:
                raise IOError('ETag changed/missing; partial retained')
        else:
            if status != 200:
                raise IOError('Expected complete 200 response')
            total = None
        length = response.headers.get('Content-Length')
        if length is not None:
            if not length.isdigit() or int(length) <= 0:
                raise IOError('Invalid Content-Length')
            if total is not None and int(length) != total-offset:
                raise IOError('Content-Length/Range mismatch')
            total = offset + int(length)
        if total is not None and (total > max_bytes or (size is not None and total != size)):
            raise IOError('Response length differs from pinned size/budget')
        limit = size if size is not None else (total or max_bytes)
        if shutil.disk_usage(destination.parent).free < reserve + limit-offset:
            raise OSError('Insufficient transfer space plus reserve')
        record = dict(identity, schema='pi0.amd.download.v2', etag=etag,
                      content_length=total, content_range=cr, started_offset=offset,
                      bytes=offset, status='partial')
        _write_json(metadata, record)
        try:
            with partial.open('ab' if offset else 'wb') as stream:
                count = offset
                while True:
                    if time.monotonic()-started >= max_seconds:
                        raise TimeoutError('Download attempt deadline reached; partial retained')
                    chunk = response.read1(min(chunk_size, limit-count+1))
                    if not chunk:
                        break
                    if count + len(chunk) > limit:
                        raise IOError('Response exceeds pinned length/byte budget')
                    if shutil.disk_usage(destination.parent).free < reserve + len(chunk):
                        raise OSError('Disk reserve reached; partial retained')
                    stream.write(chunk)
                    count += len(chunk)
            if total is not None and count != total:
                raise IOError('Truncated transfer; partial retained')
            count = checked(partial)
            os.replace(partial, destination)
            record.update(status='complete', path=str(destination), bytes=count, sha256=sha)
            _write_json(destination.with_name(destination.name + '.json'), record)
            metadata.unlink(missing_ok=True)
            return record
        except Exception:
            record.update(bytes=partial.stat().st_size if partial.exists() else 0, status='partial')
            _write_json(metadata, record)
            raise
