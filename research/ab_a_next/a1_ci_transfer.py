"""Strict A1 CPU-audit profile for the pinned cloud-to-Drive transport.

Package the unchanged a02_ci_transfer.py as sibling ab_a_transfer_base.py.
Secrets enter only through AB_A_TRANSFER_SPEC in the hosted runner environment.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import signal
import sys
import tarfile
import tempfile


RUN_ID = 'ab_a_next_a1_population_20261112_002'
REF = 'lotus30/doastra-ab-a-next-a1-audit-20261112-002'
BASE_SHA256 = 'bc42826b1f0eb6b452969d612d3f0e5cca178971e92559a13357f27ff8a3260a'
MAX_ARCHIVE_BYTES = 8 * 1024**2
MAX_MEMBER_BYTES = 512 * 1024
REQUIRED = {'INPUTS.json', 'cloud_journal_audit.py', 'COMPUTE.json', 'MANIFEST.json'}
OPTIONAL = {f'POPULATION_AUDIT_{index:03}.json' for index in range(1, 6)}


def load_base(path=None):
    path = Path(path) if path is not None else Path(__file__).with_name('ab_a_transfer_base.py')
    if hashlib.sha256(path.read_bytes()).hexdigest() != BASE_SHA256:
        raise RuntimeError('transfer_base_source_mismatch')
    spec = importlib.util.spec_from_file_location('ab_a_a1_transport_base', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_spec(raw, base):
    require = base.require
    require(len(raw.encode()) <= base.MAX_JSON_BYTES, 'transfer_spec_too_large')
    spec = json.loads(raw)
    require(type(spec) is dict and set(spec) == {
        'source_url', 'upload_url', 'drive_access_token', 'drive_expiry_epoch',
        'archive', 'folder_id', 'drive_file_id', 'run_id', 'prep', 'compact_results',
    }, 'invalid_transfer_spec')
    require(spec['run_id'] == RUN_ID, 'invalid_a1_run_id')
    archive = spec['archive']
    require(type(archive) is dict and set(archive) == {'name', 'bytes', 'sha256', 'files'}, 'invalid_archive')
    digest = archive['sha256']
    require(isinstance(digest, str) and base.SHA256.fullmatch(digest), 'invalid_archive_sha256')
    require(archive['name'] == f'doastra_{RUN_ID}_{digest[:16]}.tar.gz', 'invalid_archive_name')
    require(type(archive['bytes']) is int and 0 < archive['bytes'] <= MAX_ARCHIVE_BYTES, 'invalid_archive_size')
    for key in ('folder_id', 'drive_file_id'):
        require(isinstance(spec[key], str) and base.DRIVE_ID.fullmatch(spec[key]), 'invalid_drive_id')
    require(spec['folder_id'] != spec['drive_file_id'], 'invalid_drive_destination')
    require(isinstance(spec['drive_access_token'], str) and
            re.fullmatch(r'[A-Za-z0-9._~+/=-]{20,4096}', spec['drive_access_token']), 'invalid_drive_access_token')
    expiry = spec['drive_expiry_epoch']
    require(type(expiry) in (int, float) and math.isfinite(expiry), 'invalid_drive_access_expiry')
    base.require_access(spec)
    prep = spec['prep']
    require(type(prep) is dict and set(prep) == {
        'ref', 'kernel_id', 'version', 'provider_status', 'source_sha256', 'run_id',
        'automatic_replay', 'compact_names', 'archive',
    }, 'invalid_prep_identity')
    require(prep['ref'] == REF and prep['run_id'] == RUN_ID and prep['automatic_replay'] is False,
            'compute_identity_mismatch')
    require(type(prep['kernel_id']) is int and prep['kernel_id'] > 0 and type(prep['version']) is int and
            prep['version'] > 0 and prep['provider_status'] == 'COMPLETE', 'invalid_prep_version')
    require(isinstance(prep['source_sha256'], str) and base.SHA256.fullmatch(prep['source_sha256']),
            'invalid_prep_source_sha256')
    require(prep['compact_names'] == ['COMPUTE.json'], 'invalid_prep_compact_names')
    require(prep['archive'] == {key: archive[key] for key in ('name', 'bytes', 'sha256')}, 'compute_archive_mismatch')
    members = archive['files']
    require(type(members) is list and 4 <= len(members) <= 12, 'invalid_member_manifest')
    indexed = {}
    for member in members:
        require(type(member) is dict and set(member) == {'name', 'bytes', 'sha256'}, 'invalid_member')
        name = member['name']
        require(isinstance(name, str) and name in REQUIRED | OPTIONAL and
                name == PurePosixPath(name).as_posix() and name not in indexed, 'invalid_member_name')
        require(type(member['bytes']) is int and 0 < member['bytes'] <= MAX_MEMBER_BYTES and
                isinstance(member['sha256'], str) and base.SHA256.fullmatch(member['sha256']), 'invalid_member_proof')
        indexed[name] = member
    require(REQUIRED <= indexed.keys() and sum(row['bytes'] for row in members) <= MAX_ARCHIVE_BYTES,
            'a1_evidence_bound_exceeded')
    require(indexed['COMPUTE.json']['bytes'] <= 16*1024 and spec['compact_results'] == [indexed['COMPUTE.json']],
            'invalid_compact_result')
    base.source_endpoint(spec['source_url'])
    upload = base.endpoint(spec['upload_url'])
    require(upload.hostname == base.DRIVE_HOST and upload.path == '/upload/drive/v3/files' and
            len(base.parse_qs(upload.query).get('upload_id', [])) == 1, 'invalid_drive_upload_session')
    return spec


def verify_payload(path, spec, base):
    """Bind internal manifest and compact compute without loading scientific data."""
    base.verify_members(path, spec['archive'])
    indexed = {row['name']: row for row in spec['archive']['files']}
    with tarfile.open(path, 'r:gz') as archive:
        def read(name):
            with archive.extractfile(name) as stream:
                return json.load(stream)
        manifest = read('MANIFEST.json')
        # MANIFEST.json is externally pinned; its internal list predates itself.
        expected = {name: row for name, row in indexed.items() if name != 'MANIFEST.json'}
        rows = manifest.get('files') if type(manifest) is dict else None
        base.require(type(rows) is list and len(rows) == len(expected) and
                     all(type(row) is dict and row.get('name') in expected and row == expected[row['name']] for row in rows)
                     and len({row['name'] for row in rows}) == len(rows), 'a1_internal_manifest_mismatch')
        compute, inputs = read('COMPUTE.json'), read('INPUTS.json')
        base.require(type(compute) is dict and type(inputs) is dict and
                     compute.get('run_id') == inputs.get('run_id') == RUN_ID and
                     compute.get('automatic_replay') is False, 'a1_payload_identity_mismatch')
        base.require(all(type(compute.get(key)) is int and compute[key] == 0 for key in
                         ('native_calls', 'policy_queries', 'optimizer_updates', 'model_loads')), 'a1_nonzero_scientific_work')
        base.require(compute.get('status') in {'CPU_COMPUTED_DURABLE_UPLOAD_PENDING',
                     'PARTIAL_OR_FAILED_DURABLE_UPLOAD_PENDING'}, 'a1_compute_status_mismatch')
        base.require(compute.get('pins_sha256') == indexed['INPUTS.json']['sha256'] and
                     compute.get('source_sha256') == indexed['cloud_journal_audit.py']['sha256'], 'a1_payload_source_mismatch')


def transfer(spec, opener, base):
    archive = spec['archive']
    with tempfile.TemporaryDirectory(prefix='ab-a-a1-transfer-') as temporary:
        path = Path(temporary)/'archive.tar.gz'
        with base.source_response(opener, spec['source_url']) as response, path.open('xb') as target:
            base.verify_body(response, archive, target)
        verify_payload(path, spec, base)
        base.upload_archive(opener, spec, path)
        base.readback(opener, spec)
    uploaded = {key: archive[key] for key in ('name', 'bytes', 'sha256')}
    uploaded.update(file_id=spec['drive_file_id'], provider_readback='FULL_BYTE_SHA256_PASS')
    return dict(schema='cloud-direct-write-v1', run_id=RUN_ID, compute=spec['prep'],
                folder_id=spec['folder_id'], archive=archive, uploaded=uploaded,
                intended_file_id=spec['drive_file_id'], compact_results=spec['compact_results'],
                status='FULL_BYTE_SHA256_PASS', automatic_replay=False, provider_mutations=1, scientific_calls=0)


def main():
    try:
        base = load_base()
        signal.signal(signal.SIGALRM, base.deadline)
        signal.alarm(base.WALL_SECONDS)
        spec = parse_spec(os.environ.pop('AB_A_TRANSFER_SPEC', ''), base)
        result = transfer(spec, base.build_opener(base.NoRedirect()), base)
    except Exception:
        # No raw exception: URLs, OAuth fields and request headers may be secret.
        print('AB_A_TRANSFER_FAILED invalid_input_or_transport_failure', file=sys.stderr, flush=True)
        return 1
    finally:
        if hasattr(signal, 'SIGALRM'):
            signal.alarm(0)
    print('AB_A_TRANSFER_RECEIPT ' + json.dumps(result, separators=(',', ':')), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
