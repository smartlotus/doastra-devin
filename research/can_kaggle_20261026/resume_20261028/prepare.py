"""Small, offline Can diagnostic inputs; never imports a provider or native worker."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

ROOT = Path(__file__).resolve().parents[3]
REPORT = ROOT / 'reports/can_kaggle_20261026/resume_20261028'
PACKET = 'reports/branch3_can_r2_20261020/can_win_diag_r4_host_handoff/SCIENCE_PACKET_R2.json'
PACKET_SHA = '3da219e42f49a47f40fb0e61b4c0e08aee621714642bf0d711ba1fd03237473f'
ARCHIVE = '.runtime/can_kaggle_20261026/environment_restore006/environment.tar'
READBACK = '.runtime/can_kaggle_20261026/runtime012_stage/upload/readback_alias014/READBACK_ALIAS014.json'
READBACK_SHA = '61d08632454408c5dfd4e1dec4be1f95bf22bd1db11dc296434f76168bd964f0'
MAP = '.runtime/can_kaggle_20261026/runtime009/LIBRARY_MAP.json'
MAP_SHA = '4c607ca2a120c771bedbb08055ed92778b6c4eedd906dadf4424273a0be81fcd'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def bound(rel, expected):
    path = ROOT / rel
    if sha(path) != expected:
        raise ValueError('Bound source changed: ' + rel)
    return path


def payloads(raw, expected):
    """Validate all bytes before any output write; never use extract/extractall."""
    result = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)):
            raise ValueError('Duplicate input member')
        if set(names) != set(expected) | {'INPUT_MANIFEST.json'}:
            raise ValueError('Unexpected exact input member set')
        for member in members:
            p = PurePosixPath(member.name)
            if p.is_absolute() or '..' in p.parts or '\\' in member.name or ':' in member.name or not member.isfile():
                raise ValueError('Unsafe input member')
            if member.name not in expected:
                continue
            row = expected[member.name]
            if member.size != row['bytes']:
                raise ValueError('Input member size differs')
            data = archive.extractfile(member).read(row['bytes'] + 1)
            if hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError('Input member SHA differs')
            result[member.name] = data
    return result


def inspect():
    packet = read(bound(PACKET, PACKET_SHA))
    contract_ref = packet['parent_frozen_contract']
    contract = read(bound(contract_ref['path'], contract_ref['sha256']))
    for path, digest in packet['source_files'].items():
        bound(path, digest)
    receipt = read(bound(READBACK, READBACK_SHA))
    staging = read(ROOT / 'reports/can_kaggle_20261026/runtime012_stage/STAGING.json')
    if receipt['status'] != 'PRIVATE_VERSION1_EXACT_ALIAS_FULL_BYTES_VERIFIED' or receipt['dataset'] != 'lotus30/can-cpu-restore-assets012/1':
        raise ValueError('Wrong provider input receipt')
    if set(receipt['files']) != set(staging['files']):
        raise ValueError('Readback file set differs')
    for name, row in staging['files'].items():
        if any(receipt['files'][name][key] != row[key] for key in ('bytes', 'sha256')):
            raise ValueError('Readback byte identity differs')
    mapping = read(bound(MAP, MAP_SHA))
    if len(mapping['files']) != 18 or len({r['original_path'] for r in mapping['files']}) != 18:
        raise ValueError('Expected 18 original mapped libraries')
    dynamic = read(ROOT / 'reports/can_kaggle_20261026/runtime009/DYNAMIC_RESULT.json')
    if dynamic['map_sha256'] != MAP_SHA or not all(r['loaded'] for r in dynamic['files']) or len(dynamic['files']) != 18:
        raise ValueError('Historical dynamic map evidence differs')
    # One retained archive: no re-download, wheel extraction or environment copy.
    env = packet['input_refs']['environment']
    archive_path = bound(ARCHIVE, env['sha256'])
    if archive_path.stat().st_size != env['bytes']:
        raise ValueError('Archive length differs')
    with tarfile.open(archive_path, 'r:') as archive:
        member = archive.getmember('inputs.tar.gz')
        if not member.isfile() or member.size > 1024 * 1024:
            raise ValueError('Unexpected input archive size/type')
        raw = archive.extractfile(member).read()
    if hashlib.sha256(raw).hexdigest() != packet['input_refs']['environment_members']['inputs_archive_sha256']:
        raise ValueError('Nested archive SHA differs')
    files = payloads(raw, packet['input_refs']['exact_input_files'])
    result = dict(status='EXACT_INPUTS_PREPARED_NATIVE_NOT_EXECUTED',
        packet_sha256=PACKET_SHA, original_contract=contract_ref,
        archive=dict(path=ARCHIVE, **env), input_files=packet['input_refs']['exact_input_files'],
        input_bytes=sum(map(len, files.values())), source_files=packet['source_files'],
        provider_input_receipt=dict(path=READBACK, sha256=READBACK_SHA, files=26,
            historical_full_readback=True, provider_requeried=False),
        library_map=dict(path=MAP, sha256=MAP_SHA, libraries=18,
            historical_dynamic_load_reused=True, live_library_load_repeated=False),
        scientific_question='Does reset-component drift persist under the exact original inputs, as opposed to transport or environment reconstruction failure?',
        controls=packet['workload'], engineering_seed=contract['engineering_seed'],
        child_rss_soft_stop_bytes=contract['child_rss_soft_stop_bytes'],
        technical_no_progress_seconds=contract['technical_no_progress_seconds'],
        cpu_restore_budget_seconds=2400, budget_extension=False,
        old_closed_identity_runnable=False, native_launch_ready=False,
        native_calls=0, optimizer_updates=0, student='NOT_MEASURED',
        restore_acceptance_present=(ROOT / 'reports/can_kaggle_20261026/runtime010/ACCEPTANCE.json').exists(),
        scoped_cpu012_lifecycle_present=(ROOT / '.runtime/can_kaggle_20261026/runtime012_stage/lifecycle').exists(),
        scope_note='Local exact paths only; absence here does not prove provider absence.')
    return result, files


def prepare(destination):
    destination = Path(destination).resolve()
    if destination == REPORT.resolve() or not destination.is_relative_to(REPORT.resolve()):
        raise ValueError('Use a fresh child of the assigned report directory')
    if destination.exists():
        raise FileExistsError('Preserve existing preparation; use check rather than replay')
    result, files = inspect()
    destination.mkdir(parents=True)
    for name, data in files.items():
        target = destination / 'inputs' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(data)
        if sha(target) != result['input_files'][name]['sha256']:
            raise ValueError('Prepared input readback differs')
    with (destination / 'INPUT_CONFIGURATION.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'prepare'])
    parser.add_argument('--destination', type=Path, default=REPORT / 'prepared001')
    args = parser.parse_args()
    result = inspect()[0] if args.action == 'check' else prepare(args.destination)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
