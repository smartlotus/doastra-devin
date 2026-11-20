"""Preserve the four original A02 checkpoints in a hosted transfer runner."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import tarfile
import tempfile
from urllib.parse import parse_qs

if __package__:
    from . import a02_ci_transfer as transport
else:
    import a02_ci_transfer as transport


RUN_ID = 'ab_a_a02_evidence_20261111_002'
SOURCES = {
    8: (144409049, '506a81d324518474a66305591dd6265c2c16be192d88ff24b0c6a01eba98ac38'),
    9: (144413355, '9dc9e3283ef07e689ad348ee197a88428bfc94ae32b38ab4b54244dc0d5692a3'),
    10: (144418820, 'f4ff2fe92e455a8f6baaa1863435cb1c0603e97719f671cc5d9bf2b3c21d4839'),
    11: (144424527, 'f2c6c817f391ddd2e669bf1f0e692adf309d5680f7259f9d1e8396e1f4dfd4e2'),
}
CHECKPOINT = dict(status='NATIVE_STOP_CHECKPOINT_WRITTEN', root_index=0, branch_index=0,
                  seed=46005, next_control=16, controls_before_stop=16, automatic_replay=False)
REQUIRED = {'ATTEMPT.json': 64*1024, 'CHECKPOINT.json': 64*1024, 'checkpoint.pkl': 32*1024**2}
OPTIONAL = {'NATIVE_PHASE1_STDOUT.txt': 2*1024**2, 'NATIVE_PHASE1_STDERR.txt': 2*1024**2,
            'NATIVE_PHASE1_RETURN.json': 64*1024}
TOTAL_CAP = 128*1024**2
require = transport.require


def parse_spec(raw):
    require(len(raw.encode()) <= 512*1024, 'legacy_spec_too_large')
    spec = json.loads(raw)
    require(type(spec) is dict and set(spec) == {
        'run_id', 'folder_id', 'drive_file_id', 'drive_access_token', 'drive_expiry_epoch', 'legacy_runs',
    } and spec['run_id'] == RUN_ID, 'invalid_legacy_spec')
    for key in ('folder_id', 'drive_file_id'):
        require(isinstance(spec[key], str) and transport.DRIVE_ID.fullmatch(spec[key]), 'invalid_drive_id')
    require(spec['folder_id'] != spec['drive_file_id'], 'invalid_drive_destination')
    require(isinstance(spec['drive_access_token'], str) and
            re.fullmatch(r'[A-Za-z0-9._~+/=-]{20,4096}', spec['drive_access_token']), 'invalid_drive_access_token')
    expiry = spec['drive_expiry_epoch']
    require(type(expiry) in (int, float) and math.isfinite(expiry), 'invalid_drive_access_expiry')
    transport.require_access(spec)
    runs = spec['legacy_runs']
    require(type(runs) is list and len(runs) == 4, 'invalid_legacy_run_count')
    for attempt, row in zip(SOURCES, runs, strict=True):
        expected_run = f'ab_a_a02_native_qualification_20261110_{attempt:03d}'
        expected_ref = f'lotus30/doastra-ab-a-native-qualification-20261110-{attempt:03d}'
        require(type(row) is dict and set(row) == {
            'run_id', 'kernel_id', 'ref', 'version', 'source_sha256', 'checkpoint', 'files',
        }, 'invalid_legacy_run')
        require(row['run_id'] == expected_run and row['ref'] == expected_ref and
                type(row['kernel_id']) is int and (row['kernel_id'], row['source_sha256']) == SOURCES[attempt] and
                type(row['version']) is int and row['version'] == 1 and
                canonical(row['checkpoint']) == canonical(CHECKPOINT), 'legacy_source_identity_mismatch')
        files = row['files']
        require(type(files) is list and 3 <= len(files) <= 6, 'invalid_legacy_file_count')
        needed = {f'{expected_run}/{name}' for name in REQUIRED}
        seen = set()
        for member in files:
            require(type(member) is dict and set(member) in ({'name', 'url'}, {'name', 'url', 'sha256'}),
                    'invalid_legacy_file')
            name = member['name']
            require(isinstance(name, str) and name not in seen and (name in needed or name in OPTIONAL),
                    'unexpected_legacy_file_name')
            seen.add(name)
            transport.source_endpoint(member['url'])
            if 'sha256' in member:
                require(isinstance(member['sha256'], str) and transport.SHA256.fullmatch(member['sha256']),
                        'invalid_legacy_file_pin')
        require(needed <= seen, 'missing_required_legacy_files')
    return spec


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def download(opener, item, target, limit):
    count = 0
    digest = hashlib.sha256()
    with transport.source_response(opener, item['url']) as response:
        require(response.status == 200, 'legacy_source_download_failed')
        declared = response.headers.get('Content-Length')
        if declared is not None:
            require(declared.isascii() and declared.isdecimal() and len(declared) <= 10 and int(declared) <= limit,
                    'legacy_source_declared_size_exceeded')
        with target.open('xb') as stream:
            while block := response.read(min(1024**2, limit-count+1)):
                count += len(block)
                require(count <= limit, 'legacy_source_size_exceeded')
                digest.update(block)
                stream.write(block)
        require(declared is None or int(declared) == count, 'legacy_source_length_mismatch')
    proof = dict(bytes=count, sha256=digest.hexdigest())
    require('sha256' not in item or item['sha256'] == proof['sha256'], 'legacy_source_sha256_mismatch')
    return proof


def pack(opener, spec, scratch):
    path = scratch / 'legacy.tar.gz'
    manifest, compute = [], []
    used = 0
    with path.open('xb') as raw, gzip.GzipFile(fileobj=raw, filename='', mode='wb', mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode='w|') as archive:
            for run in spec['legacy_runs']:
                run_id = run['run_id']
                file_names = []
                for item in sorted(run['files'], key=lambda member: member['name']):
                    basename = item['name'].rsplit('/', 1)[-1]
                    target = scratch / 'member'
                    limit = min(TOTAL_CAP-used, (REQUIRED | OPTIONAL)[basename])
                    proof = download(opener, item, target, limit)
                    require(proof['bytes'] > 0 or basename.endswith('.txt'), 'empty_legacy_member')
                    used += proof['bytes']
                    if basename == 'ATTEMPT.json':
                        attempt = json.loads(target.read_bytes())
                        require(attempt.get('run_id') == run_id and attempt.get('automatic_replay') is False,
                                'legacy_attempt_identity_mismatch')
                    elif basename == 'CHECKPOINT.json':
                        require(canonical(json.loads(target.read_bytes())) == canonical(run['checkpoint']),
                                'legacy_checkpoint_identity_mismatch')
                    name = f'legacy/{run_id}/{basename}'
                    info = tarfile.TarInfo(name)
                    info.size, info.mode = proof['bytes'], 0o600
                    with target.open('rb') as stream:
                        archive.addfile(info, stream)
                    target.unlink()
                    manifest.append(dict(name=name, **proof))
                    file_names.append(name)
                compute.append({key: run[key] for key in ('run_id', 'kernel_id', 'ref', 'version', 'source_sha256', 'checkpoint')}
                               | dict(files=file_names))
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    proof = dict(name=f'doastra_{RUN_ID}_{digest[:16]}.tar.gz', bytes=path.stat().st_size,
                 sha256=digest, files=manifest)
    require(proof['bytes'] <= TOTAL_CAP, 'legacy_archive_size_exceeded')
    transport.verify_members(path, proof)
    return path, proof, compute


def drive_headers(spec):
    return {'Authorization': 'Bearer '+spec['drive_access_token']}


def create_session(opener, spec, archive):
    transport.require_access(spec)
    host = transport.DRIVE_HOST
    base = f'https://{host}/drive/v3/files'
    headers = drive_headers(spec)
    fields = 'id,trashed,capabilities(canAddChildren)'
    with transport.request(opener, f'{base}/{spec["folder_id"]}?fields={fields}', headers=headers) as response:
        require(response.status == 200, 'legacy_drive_folder_unavailable')
        folder = transport.read_json(response)
    require(folder.get('id') == spec['folder_id'] and folder.get('trashed') is False and
            folder.get('capabilities', {}).get('canAddChildren') is True, 'legacy_drive_folder_mismatch')
    with transport.request(opener, f'{base}/{spec["drive_file_id"]}?fields=id', headers=headers) as response:
        if response.status == 200:
            require(transport.read_json(response).get('id') == spec['drive_file_id'], 'legacy_drive_id_mismatch')
            return None  # Reconcile the existing object with full readback below.
        require(response.status == 404, 'legacy_drive_id_unavailable')
    transport.require_access(spec)
    endpoint = f'https://{host}/upload/drive/v3/files'
    metadata = dict(id=spec['drive_file_id'], name=archive['name'], parents=[spec['folder_id']],
                    appProperties=dict(doastra_line='ab_a', run_id=RUN_ID, sha256=archive['sha256']))
    headers.update({'Content-Type': 'application/json', 'X-Upload-Content-Length': str(archive['bytes']),
                    'X-Upload-Content-Type': 'application/gzip'})
    with transport.request(opener, endpoint+'?uploadType=resumable&fields=id', method='POST',
                           headers=headers, data=canonical(metadata).encode()) as response:
        require(response.status in (200, 201), 'legacy_drive_session_create_failed')
        url = response.headers.get('Location')
    parsed = transport.endpoint(url)
    require(parsed.hostname == host and parsed.path == '/upload/drive/v3/files' and
            len(parse_qs(parsed.query).get('upload_id', [])) == 1, 'invalid_legacy_upload_session')
    return url


def transfer(spec, opener):
    with tempfile.TemporaryDirectory(prefix='ab-a-legacy-hosted-') as folder:
        path, archive, compute = pack(opener, spec, Path(folder))
        upload_url = create_session(opener, spec, archive)
        bound = dict(spec, archive=archive)
        if upload_url is not None:
            transport.upload_archive(opener, dict(bound, upload_url=upload_url), path)
        transport.readback(opener, bound)
    uploaded = {key: archive[key] for key in ('name', 'bytes', 'sha256')}
    uploaded.update(file_id=spec['drive_file_id'], provider_readback='FULL_BYTE_SHA256_PASS')
    return dict(schema='ab-a-legacy-hosted-v1', status='FULL_BYTE_SHA256_PASS', run_id=RUN_ID,
                folder_id=spec['folder_id'], archive=archive, uploaded=uploaded, compute=compute,
                legacy_controls_preserved=64, native_controls=0, scientific_calls=0, optimizer_updates=0,
                automatic_replay=False)


def main():
    try:
        signal.signal(signal.SIGALRM, transport.deadline)
        signal.alarm(transport.WALL_SECONDS)
        spec = parse_spec(os.environ.pop('AB_A_LEGACY_HOSTED_SPEC', ''))
        result = transfer(spec, transport.build_opener(transport.NoRedirect()))
    except Exception:
        print('AB_A_LEGACY_HOSTED_FAILED input_or_transfer_needs_reconciliation', file=sys.stderr, flush=True)
        return 1
    finally:
        signal.alarm(0)
    print('AB_A_LEGACY_HOSTED_RECEIPT '+canonical(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
