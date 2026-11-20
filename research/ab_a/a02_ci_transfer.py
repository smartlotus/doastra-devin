"""Publish one completed A02 archive from a private cloud runner into Drive."""

import hashlib
import http.client
import json
import math
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import signal
import sys
import tempfile
import tarfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


CHUNK_BYTES = 8 * 1024**2
MAX_ARCHIVE_BYTES = 1024**3
MAX_JSON_BYTES = 48 * 1024
WALL_SECONDS = 600
TRANSIENT = {429, 500, 502, 503, 504}
REDIRECT = {301, 302, 303, 307, 308}
DRIVE_HOST = 'www.googleapis.com'
DRIVE_ID = re.compile(r'[A-Za-z0-9_-]{10,128}')
SHA256 = re.compile(r'[a-f0-9]{64}')


class TransferError(RuntimeError):
    """A sanitized failure safe to report in the hosted-runner log."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def require(condition, reason):
    if not condition:
        raise TransferError(reason)


def endpoint(url):
    require(isinstance(url, str) and 0 < len(url) <= 16384 and
            not any(ord(char) <= 32 or ord(char) >= 127 for char in url), 'invalid_url')
    parsed = urlsplit(url)
    require(parsed.scheme == 'https' and parsed.hostname and
            parsed.netloc == parsed.hostname and not parsed.fragment, 'invalid_endpoint')
    return parsed


def source_endpoint(url):
    parsed = endpoint(url)
    require(parsed.hostname in {'www.kaggle.com', 'www.kaggleusercontent.com', 'storage.googleapis.com'} or
            parsed.hostname.endswith('.storage.googleapis.com'), 'unexpected_kaggle_output_host')


def require_access(spec):
    require(spec['drive_expiry_epoch'] > time.time() + 30, 'drive_access_expired_or_expiring')


def parse_spec(raw):
    require(len(raw.encode()) <= MAX_JSON_BYTES, 'transfer_spec_too_large')
    spec = json.loads(raw)
    require(type(spec) is dict and set(spec) == {
        'source_url', 'upload_url', 'drive_access_token', 'drive_expiry_epoch',
        'archive', 'folder_id', 'drive_file_id', 'run_id', 'prep', 'compact_results',
    }, 'invalid_transfer_spec')
    run_id = spec['run_id']
    require(isinstance(run_id, str) and re.fullmatch(r'ab_a_(?:a02_(?:native|fte_parity|rng_shadow|interface|evidence)|a03_(?:baseline|mechanism)|a04_pair)_20[0-9]{6}_[0-9]{3}', run_id), 'invalid_run_id')
    mechanism = run_id.startswith('ab_a_a03_mechanism_')
    paired = run_id.startswith('ab_a_a04_pair_')
    variable_manifest = run_id.startswith(('ab_a_a02_interface_', 'ab_a_a02_evidence_', 'ab_a_a03_baseline_')) or mechanism or paired
    fte = run_id.startswith('ab_a_a02_fte_parity_')
    native_qualification = run_id.startswith('ab_a_a02_native_qualification_')
    member_names = ({'ATTEMPT.json', 'encoder.safetensors', 'fte_parity_trace.npz', 'AB_A_FTE_PARITY.json'}
                    if fte else {'native_trace.npz', 'AB_A_NATIVE_RESULT.json'})
    result_name = 'AB_A_FTE_PARITY.json' if fte else 'AB_A_NATIVE_RESULT.json'
    if run_id.startswith('ab_a_a02_rng_shadow_'):
        member_names = {'ATTEMPT.json', 'AB_A_RNG_SHADOW.json', 'RNG_PROGRESS.json', 'rng_shadow_trace.npz'}
        result_name = 'AB_A_RNG_SHADOW.json'
    if native_qualification:
        member_names = {'ATTEMPT.json', 'CHECKPOINT.json', 'AB_A_NATIVE_QUALIFICATION.json',
                        'NATIVE_PROGRESS.json', 'checkpoint.pkl'}
        result_name = 'AB_A_NATIVE_QUALIFICATION.json'
    if variable_manifest:
        result_name = ('AB_A_INTERFACE_RESULT.json' if run_id.startswith('ab_a_a02_interface_')
                       else 'AB_A_EVIDENCE_RESULT.json')
        if run_id.startswith('ab_a_a03_baseline_'):
            result_name = 'AB_A_BASELINE_RESULT.json'
        if mechanism:
            result_name = 'AB_A_MECHANISM_RESULT.json'
        if paired:
            result_name = 'AB_A_PAIR_RESULT.json'
    archive = spec['archive']
    require(type(archive) is dict and set(archive) == {'name', 'bytes', 'sha256', 'files'}, 'invalid_archive')
    digest = archive['sha256']
    require(isinstance(digest, str) and SHA256.fullmatch(digest), 'invalid_archive_sha256')
    require(archive['name'] == f'doastra_{run_id}_{digest[:16]}.tar.gz', 'invalid_archive_name')
    size = archive['bytes']
    require(type(size) is int and 0 < size <= MAX_ARCHIVE_BYTES, 'invalid_archive_size')
    for key in ('folder_id', 'drive_file_id'):
        require(isinstance(spec[key], str) and DRIVE_ID.fullmatch(spec[key]), 'invalid_drive_id')
    require(spec['folder_id'] != spec['drive_file_id'], 'invalid_drive_destination')
    token = spec['drive_access_token']
    require(isinstance(token, str) and re.fullmatch(r'[A-Za-z0-9._~+/=-]{20,4096}', token),
            'invalid_drive_access_token')
    expiry = spec['drive_expiry_epoch']
    require(type(expiry) in (int, float) and math.isfinite(expiry), 'invalid_drive_access_expiry')
    require_access(spec)
    prep = spec['prep']
    require(type(prep) is dict and set(prep) == {
        'ref', 'kernel_id', 'version', 'provider_status', 'source_sha256', 'run_id', 'automatic_replay', 'compact_names', 'archive',
    }, 'invalid_prep_identity')
    require(isinstance(prep['ref'], str) and re.fullmatch(r'lotus30/[a-z0-9][a-z0-9-]{0,127}', prep['ref']),
            'invalid_prep_ref')
    require(type(prep['kernel_id']) is int and prep['kernel_id'] > 0 and
            type(prep['version']) is int and prep['version'] > 0 and prep['provider_status'] == 'COMPLETE',
            'invalid_prep_version')
    require(isinstance(prep['source_sha256'], str) and SHA256.fullmatch(prep['source_sha256']),
            'invalid_prep_source_sha256')
    require(prep['run_id'] == run_id and prep['automatic_replay'] is False, 'compute_identity_mismatch')
    require(prep['archive'] == {key: archive[key] for key in ('name', 'bytes', 'sha256')},
            'compute_archive_mismatch')
    members = archive['files']
    require(type(members) is list and
            (1 <= len(members) <= (192 if paired else 128) if variable_manifest else len(members) == len(member_names)),
            'invalid_member_manifest')
    indexed = {}
    for member in members:
        require(type(member) is dict and set(member) == {'name', 'bytes', 'sha256'}, 'invalid_member')
        name = member['name']
        require(isinstance(name, str) and 0 < len(name) <= 240, 'invalid_member_name')
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and name == relative.as_posix() and
                '..' not in relative.parts and '\\' not in name and ':' not in name and
                not any(ord(char) < 32 for char in name), 'invalid_member_name')
        require((variable_manifest or name in member_names) and name not in indexed, 'invalid_member_name')
        require(type(member['bytes']) is int and (0 <= member['bytes'] if variable_manifest else 0 < member['bytes'])
                and member['bytes'] <= MAX_ARCHIVE_BYTES and
                isinstance(member['sha256'], str) and SHA256.fullmatch(member['sha256']), 'invalid_member_proof')
        indexed[member['name']] = member
    if variable_manifest:
        require(sum(member['bytes'] for member in members) <= (512 if mechanism or paired else 128) * 1024**2 and
                result_name in indexed and 0 < indexed[result_name]['bytes'] <= 256 * 1024,
                'interface_evidence_bound_exceeded')
    require(spec['compact_results'] == [indexed[result_name]], 'invalid_compact_result')
    source_endpoint(spec['source_url'])
    upload = endpoint(spec['upload_url'])
    require(upload.hostname == DRIVE_HOST and upload.path == '/upload/drive/v3/files' and
            len(parse_qs(upload.query).get('upload_id', [])) == 1, 'invalid_drive_upload_session')
    return spec


def request(opener, url, *, method='GET', headers=None, data=None):
    request_headers = {'Accept-Encoding': 'identity'}
    request_headers.update(headers or {})
    try:
        return opener.open(Request(url, method=method, headers=request_headers, data=data), timeout=30)
    except HTTPError as error:
        return error


def source_response(opener, url):
    for _ in range(3):
        source_endpoint(url)
        response = request(opener, url)
        if response.status not in REDIRECT:
            return response
        with response:
            location = response.headers.get('Location')
        require(location, 'kaggle_redirect_missing_location')
        url = urljoin(url, location)
    raise TransferError('kaggle_redirect_limit')


def verify_body(response, archive, target=None):
    require(response.status == 200, f'download_http_{response.status}')
    expected = archive['bytes']
    declared = response.headers.get('Content-Length')
    if declared is not None:
        require(declared == str(expected), 'download_length_mismatch')
    digest = hashlib.sha256()
    count = 0
    while block := response.read(CHUNK_BYTES):
        count += len(block)
        require(count <= expected, 'download_exceeded_bound')
        digest.update(block)
        if target is not None:
            target.write(block)
    require(count == expected and digest.hexdigest() == archive['sha256'], 'download_byte_proof_mismatch')


def read_json(response):
    body = response.read(MAX_JSON_BYTES + 1)
    require(len(body) <= MAX_JSON_BYTES, 'provider_json_exceeded_bound')
    value = json.loads(body)
    require(type(value) is dict, 'invalid_provider_json')
    return value


def upload_archive(opener, spec, path):
    """Recover within the same session after an ambiguous or partial PUT."""
    size = spec['archive']['bytes']
    offset = recoveries = 0
    query = False
    with path.open('rb') as stream:
        while offset < size or query:
            require_access(spec)
            stream.seek(offset)
            body = b'' if query else stream.read(min(CHUNK_BYTES, size - offset))
            require(query or body, 'local_archive_truncated')
            end = offset + len(body)
            content_range = f'bytes */{size}' if query else f'bytes {offset}-{end - 1}/{size}'
            headers = {
                'Content-Type': 'application/gzip',
                'Content-Length': str(len(body)),
                'Content-Range': content_range,
            }
            try:
                with request(opener, spec['upload_url'], method='PUT', headers=headers, data=body) as response:
                    status = response.status
                    if status in (200, 201):
                        require(query or end == size, 'drive_upload_completed_early')
                        require(read_json(response).get('id') == spec['drive_file_id'],
                                'drive_uploaded_id_mismatch')
                        return
                    if status == 308:
                        raw_range = response.headers.get('Range')
                        match = re.fullmatch(r'bytes=0-(\d+)', raw_range or '')
                        require(not raw_range or match, 'invalid_drive_upload_range')
                        confirmed = int(match[1]) + 1 if match else 0
                        require(offset <= confirmed <= (size if query else end) and confirmed < size,
                                'drive_upload_range_mismatch')
                        if query or confirmed > offset:
                            offset, query = confirmed, False
                            continue
                    else:
                        require(status in TRANSIENT, f'drive_upload_http_{status}')
            except (URLError, TimeoutError, ConnectionError, http.client.HTTPException):
                pass
            require(recoveries < 3, 'drive_upload_needs_reconciliation')
            recoveries += 1
            time.sleep(2 ** (recoveries - 1))
            query = True
    raise TransferError('drive_upload_missing_completion')


def readback(opener, spec):
    archive = spec['archive']
    base = f'https://{DRIVE_HOST}/drive/v3/files/{spec["drive_file_id"]}'
    headers = {'Authorization': 'Bearer ' + spec['drive_access_token']}
    require_access(spec)
    fields = 'id,name,parents,size,sha256Checksum,trashed'
    with request(opener, f'{base}?fields={fields}', headers=headers) as response:
        require(response.status == 200, f'drive_metadata_http_{response.status}')
        meta = read_json(response)
    require(meta.get('id') == spec['drive_file_id'] and meta.get('name') == archive['name'] and
            meta.get('parents') == [spec['folder_id']] and meta.get('size') == str(archive['bytes']) and
            meta.get('trashed') is False and meta.get('sha256Checksum', archive['sha256']) == archive['sha256'],
            'drive_metadata_mismatch')
    require_access(spec)
    with request(opener, f'{base}?alt=media', headers=headers) as response:
        verify_body(response, archive)


def verify_members(path, archive):
    indexed = {member['name']: member for member in archive['files']}
    with tarfile.open(path, 'r:gz') as stream:
        members = stream.getmembers()
        require(len(members) == len(indexed) and {member.name for member in members} == set(indexed),
                'archive_member_inventory_mismatch')
        for member in members:
            expected = indexed[member.name]
            require(member.isfile() and member.size == expected['bytes'], 'archive_member_size_mismatch')
            with stream.extractfile(member) as body:
                actual = hashlib.file_digest(body, 'sha256').hexdigest()
            require(actual == expected['sha256'], 'archive_member_sha256_mismatch')


def transfer(spec, opener):
    archive = spec['archive']
    with tempfile.TemporaryDirectory(prefix='ab-a-transfer-') as temporary:
        path = Path(temporary) / 'archive.tar.gz'
        with source_response(opener, spec['source_url']) as response, path.open('xb') as target:
            verify_body(response, archive, target)
        verify_members(path, archive)
        upload_archive(opener, spec, path)
        readback(opener, spec)
    uploaded = {key: archive[key] for key in ('name', 'bytes', 'sha256')}
    uploaded.update(file_id=spec['drive_file_id'], provider_readback='FULL_BYTE_SHA256_PASS')
    return dict(schema='cloud-direct-write-v1', run_id=spec['run_id'], compute=spec['prep'],
                folder_id=spec['folder_id'], archive=archive, uploaded=uploaded,
                intended_file_id=spec['drive_file_id'], compact_results=spec['compact_results'],
                status='FULL_BYTE_SHA256_PASS', automatic_replay=False, provider_mutations=1, scientific_calls=0)


def deadline(*_):
    raise TransferError('transfer_deadline')


def main():
    try:
        signal.signal(signal.SIGALRM, deadline)
        signal.alarm(WALL_SECONDS)
        spec = parse_spec(os.environ.pop('AB_A_TRANSFER_SPEC', ''))
        result = transfer(spec, build_opener(NoRedirect()))
    except TransferError as error:
        print(f'AB_A_TRANSFER_FAILED {error}', file=sys.stderr, flush=True)
        return 1
    except Exception:
        # Provider exceptions can contain signed URLs or request headers.
        print('AB_A_TRANSFER_FAILED invalid_input_or_transport_failure', file=sys.stderr, flush=True)
        return 1
    finally:
        signal.alarm(0)
    print('AB_A_TRANSFER_RECEIPT ' + json.dumps(result, separators=(',', ':')), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
