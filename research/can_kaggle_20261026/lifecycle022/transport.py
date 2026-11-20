"""Can STOP and immutable raw-evidence transport; no authentication at import.

Root supplies original PublicDrive and DriveAPI instances. This does not grant
scientific admission, refresh credentials, or certify resource release.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
import time

from extensions.can_r2.min_path_drive_v2 import sha, PROVIDER_TIER

API = 'https://www.googleapis.com/drive/v3/files'


def generation(contract_sha, kind):
    if not re.fullmatch('[a-f0-9]{64}', contract_sha) or kind not in ('stop', 'raw'):
        raise ValueError('Exact contract and known object kind required')
    return 'can022-' + contract_sha + '-' + kind


def save(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())


def publish_stop(drive, base, contract_sha, deadline):
    """Root control operation: original PublicDrive.put, no invented receipt."""
    path = Path(base) / 'STOP_REQUEST_022.json'
    save(path, dict(action='STOP', contract_sha256=contract_sha))
    return drive.put(path, generation(contract_sha, 'stop'), deadline)


def poll_stop(api, parent, contract_sha, base):
    """One bounded-transport poll; caller schedules it within actual deadlines.

    API must be original DriveAPI with its configured timeout/ShortAuth. Errors
    propagate: callers must stop locally on lost control, never treat it as no STOP.
    """
    if not re.fullmatch('[A-Za-z0-9_-]+', parent):
        raise ValueError('Exact namespace required')
    gen = generation(contract_sha, 'stop')
    response = api.request('GET', API, params={
        'q': f"'{parent}' in parents and trashed = false and name contains '{gen}-'",
        'fields': 'nextPageToken,files(id,name,size,parents,appProperties)',
        'pageSize': 100, 'spaces': 'drive'})
    try:
        listing = response.json()
    finally:
        response.close()
    rows = listing.get('files', [])
    if listing.get('nextPageToken') or len(rows) > 1:
        raise ValueError('Ambiguous STOP generation')
    if not rows:
        return False
    row = rows[0]
    digest = row.get('appProperties', {}).get('sha256', '')
    size = int(row.get('size', -1))
    if (not re.fullmatch('[a-f0-9]{64}', digest) or not 0 < size <= 4096
            or row.get('name') != gen + '-' + digest or parent not in row.get('parents', [])
            or row.get('appProperties', {}).get('doastra_line') != 'can'):
        raise ValueError('STOP provider identity differs')
    raw = io.BytesIO()
    if api.verify_bytes(row['id'], digest, size, raw) != size:
        raise ValueError('STOP full readback length differs')
    content = raw.getvalue()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError('STOP full readback hash differs')
    if json.loads(content) != dict(action='STOP', contract_sha256=contract_sha):
        raise ValueError('Foreign STOP binding')
    base = Path(base)
    if not (base / 'STOP').exists():
        save(base / 'STOP', dict(reason='REMOTE_STOP_FULL_READBACK', contract_sha256=contract_sha))
    return True


def finalize(drive, base, contract_sha, archive, deadline):
    """After controller021 exit: preserve all run bytes, upload + full readback.

    No archive of a live or unconfirmed tree. No private/source directories enter
    the archive. Requires exclusive ownership after WORKER_EXIT; no retry here.
    """
    base, archive = Path(base).resolve(), Path(archive).resolve()
    contract = base / 'NATIVE_CONTRACT.json'
    if sha(contract) != contract_sha:
        raise ValueError('Actual contract identity differs')
    exit_path = base / 'owned_process021/WORKER_EXIT.json'
    if json.loads(exit_path.read_text()).get('owned_exit_confirmed') is not True:
        raise ValueError('Owned process exit not confirmed')
    if archive.is_relative_to(base / 'run') or archive.exists():
        raise ValueError('Fresh archive outside raw tree required')
    if time.time() >= deadline:
        raise TimeoutError('No finalization window remains')
    # Original validator requires actual access-only token through deadline+60.
    # Renewal must happen at a closed boundary via Root, never a fabricated grant.
    drive.token_ready(deadline)
    paths = [contract, exit_path]
    for folder in ('run', 'owned_process021'):
        root = base / folder
        if root.is_symlink() or not root.is_dir():
            raise ValueError('Actual raw directory required')
        for path in sorted(root.rglob('*')):
            if path.is_symlink():
                raise ValueError('Raw symlink forbidden')
            if path.is_file() and path not in paths:
                paths.append(path)
    before = {p.relative_to(base).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in paths}
    with tarfile.open(archive, 'x') as tar:
        for path in paths:
            if time.time() >= deadline:
                raise TimeoutError('Archive deadline; partial retained')
            tar.add(path, arcname=path.relative_to(base).as_posix(), recursive=False)
        data = json.dumps(before, sort_keys=True).encode()
        member = tarfile.TarInfo('RAW_FILES_022.json')
        member.size = len(data)
        tar.addfile(member, io.BytesIO(data))
    after = {p.relative_to(base).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in paths}
    if before != after:
        raise ValueError('Raw evidence changed; no upload')
    # Independently validate serialized bytes, not only unchanged source files.
    with tarfile.open(archive) as tar:
        for name, row in before.items():
            stream = tar.extractfile(name)
            h = hashlib.sha256()
            size = 0
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                size += len(chunk)
                h.update(chunk)
            if size != row['bytes'] or h.hexdigest() != row['sha256']:
                raise ValueError('Archive member differs')
    receipt = drive.put(archive, generation(contract_sha, 'raw'), deadline)
    if (receipt.get('tier') != PROVIDER_TIER or receipt.get('provider_readback') is not True
            or receipt.get('sha256') != sha(archive) or receipt.get('bytes') != archive.stat().st_size
            or receipt.get('parent_id') != drive.parent_id or not receipt.get('file_id')):
        raise ValueError('Actual full provider readback required')
    result = dict(status='RAW_EVIDENCE_FULL_READBACK', contract_sha256=contract_sha,
                  files=before, receipt=receipt, resource_release_verified=False)
    save(base / 'FINAL_READBACK_022.json', result)
    return result
