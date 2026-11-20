"""Offline immutable MX010 source/evidence pack. No credentials or provider IO."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

PACKET = '.runtime/mx_kaggle_20261026/mx009_source002/upload/packet010.tar.bin'
ASSESSMENT = 'reports/mx_kaggle_20261026/private_exchange001/launch010_evidence_gap001/ROOT_ASSESSMENT.json'
PREFIX = 'reports/mx_kaggle_20261026/private_exchange001/launch009_result001/science_evidence001/evaluation'
ORIGIN = '.runtime/mx_formal_v1/private/launch005/0a3bd903377247abb1376a0ea8309f4e/terminal_output_1793016840905191300/sparse_read001/evidence/run/training'
READBACK = 'reports/mx_kaggle_20261026/private_exchange001/launch008_result001/checkpoint_readback001'
ADDED = ['research/mx_suffix010_continuation_20261027/job_supervisor.py',
         'research/mx_suffix010_continuation_20261027/persistence.py',
         'research/mx_kaggle_20261026/private_exchange001/launch010_suffix001/runtime.py',
         'research/mx_kaggle_20261026/private_exchange001/launch010_suffix001/accounting.py']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_bytes())


def write(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def ref(path): return {'sha256': sha(path), 'bytes': Path(path).stat().st_size}


def copy(source, target):
    if Path(source).is_symlink() or not Path(source).is_file(): raise ValueError('Regular source required')
    target.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open('rb') as inp, target.open('xb') as out: shutil.copyfileobj(inp, out)
    if ref(source) != ref(target): raise ValueError('Copy mismatch')


def verify_bundle(bundle):
    bundle = Path(bundle)
    inventory = read(bundle / 'FILES.json')
    if {p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file()} != set(inventory) | {'FILES.json'}:
        raise ValueError('Bundle member set differs')
    for name, expected in inventory.items():
        if ref(bundle / name) != expected: raise ValueError('Bundle bytes differ: ' + name)
    return read(bundle / 'PREPARATION_INDEX.json')


def build(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    output.relative_to(root / '.runtime/mx_suffix010_continuation_20261027/prepare001')
    assessment = read(root / ASSESSMENT)
    if sha(root / PACKET) != assessment['source_packet_sha256']: raise ValueError('Original packet changed')
    for name, digest in assessment['input_sha256'].items():
        if sha(root / name) != digest: raise ValueError('Assessment evidence changed: ' + name)
    originals, capsules = {}, {}
    for arm in ('C0', 'C1'):
        final = root / ORIGIN / arm / 'FINAL.json'
        readback = read(root / READBACK / (arm + '.json'))
        value = read(final)
        if (sha(final) != readback['source_receipt_sha256'] or value['provider'] != readback['provider']
                or value['step'] != 250 or value['arm'] != arm): raise ValueError('Original final250 binding differs')
        originals[arm] = ref(final)
        capsules[arm] = dict(value['provider'], local_bytes_in_bundle=False,
                             historical_full_readback=True, current_provider_reverified=False)
    output.mkdir(parents=True, exist_ok=False)
    bundle = output / 'bundle'; bundle.mkdir()
    package = bundle / 'package'; package.mkdir()
    with tarfile.open(root / PACKET) as archive:
        seen = set()
        for member in archive:
            name = PurePosixPath(member.name)
            if (not member.isfile() or name.is_absolute() or '..' in name.parts
                    or '\\' in member.name or ':' in member.name or member.name in seen):
                raise ValueError('Unsafe or duplicate packet member')
            seen.add(member.name)
            target = package / member.name; target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as inp, target.open('xb') as out: shutil.copyfileobj(inp, out)
    manifest = read(package / 'MX_EXECUTION_PACKET.json')
    if seen != set(manifest['files']) | {'MX_EXECUTION_PACKET.json'}: raise ValueError('Original 121-file closure differs')
    for name, expected in manifest['files'].items():
        if ref(package / name) != expected: raise ValueError('Original member differs: ' + name)
    for name in ADDED: copy(root / name, package / name)
    copy(root / ASSESSMENT, bundle / 'ROOT_ASSESSMENT.json')
    for unit in assessment['completed_units']:
        for suffix in ('.RESULT.json', '.npz'): copy(root / PREFIX / (unit + suffix), bundle / 'prefix' / (unit + suffix))
    for arm in ('C0', 'C1'):
        copy(root / ORIGIN / arm / 'FINAL.json', bundle / 'original_training' / arm / 'FINAL.json')
        copy(root / READBACK / (arm + '.json'), bundle / 'checkpoint_readback' / (arm + '.json'))
    index = dict(schema='mx.remaining18.offline-preparation001', status='SOURCE_AND_EVIDENCE_PACKED_NOT_RUNTIME_ADMITTED',
        original_packet=dict(path=PACKET, **ref(root / PACKET)), original_members=120,
        source_manifest=ref(package / 'MX_EXECUTION_PACKET.json'), added_sources={name: ref(package / name) for name in ADDED},
        original_contract=ref(package / 'MX_CONTRACT.json'), environment_plan=ref(package / 'MX_ENVIRONMENT.json'),
        source_files=125, completed_units=assessment['completed_units'], prospective_units=assessment['prospective_units'],
        original_training_finals=originals, checkpoint_assets=capsules,
        original009_ledger_restored=False, inherited_elapsed_upper_s=assessment['conservative_cumulative_eval_elapsed_upper_s'],
        failed007_charged_preserved_separately=assessment['failed007_charged_preserved_separately'],
        new_model_calls=0, new_native_calls=0, new_optimizer_updates=0, provider_calls=0,
        absent=['Local C0/C1 checkpoint bytes', 'Actual Linux completed preparation receipts and locked venv',
                'New endpoint/grant/boot/resource ticket', 'Root-selected finite job spec'])
    write(bundle / 'PREPARATION_INDEX.json', index)
    inventory = {p.relative_to(bundle).as_posix(): ref(p) for p in bundle.rglob('*') if p.is_file()}
    write(bundle / 'FILES.json', inventory)
    verify_bundle(bundle)
    archive_path = output / 'MX_SUFFIX010_PREPARATION.tar.gz'
    with tarfile.open(archive_path, 'x:gz') as archive:
        for p in sorted(bundle.rglob('*')):
            if p.is_file(): archive.add(p, arcname=p.relative_to(bundle).as_posix(), recursive=False)
    with tarfile.open(archive_path) as archive:
        expected = dict(inventory, **{'FILES.json': ref(bundle / 'FILES.json')})
        if set(archive.getnames()) != set(expected): raise ValueError('Archive closure differs')
        for member in archive:
            data = archive.extractfile(member).read()
            if {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()} != expected[member.name]:
                raise ValueError('Archive member readback mismatch')
    result = dict(index, bundle=str(bundle), archive=dict(path=str(archive_path), **ref(archive_path)),
                  bundle_manifest=ref(bundle / 'FILES.json'), archived_members=len(inventory) + 1,
                  total_uncompressed_bytes=sum(v['bytes'] for v in inventory.values()))
    write(output / 'BUILD_RESULT.json', result)
    return result


def materialize_training(bundle, c0, c1, output):
    """Consume already-recovered real capsules; never fetch, simulate or train."""
    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    index = verify_bundle(bundle)
    paths = {'C0': Path(c0).resolve(), 'C1': Path(c1).resolve()}
    for arm, path in paths.items():
        expected = index['checkpoint_assets'][arm]
        if ref(path) != {k: expected[k] for k in ('sha256', 'bytes')}: raise ValueError('Exact full checkpoint bytes required')
    if shutil.disk_usage(output.parent).free < sum(p.stat().st_size for p in paths.values()) + 2 * 1024**3:
        raise ValueError('Copies require checkpoint bytes plus 2GiB free reserve')
    output.mkdir(exist_ok=False)
    for arm, path in paths.items():
        target = output / arm / 'step0250.pt'
        copy(path, target)
        original = bundle / 'original_training' / arm / 'FINAL.json'
        copy(original, output / arm / 'ORIGINAL_FINAL.json')
        final = read(original); final['checkpoint'] = str(target)
        write(output / arm / 'FINAL.json', final)
    result = {'status': 'EXACT_FINAL250_BYTES_MATERIALIZED_NO_DESERIALIZATION',
              'finals': {a: dict(path=str(output / a / 'FINAL.json'), **ref(output / a / 'FINAL.json')) for a in paths},
              'original009_ledger_restored': False, 'provider_calls': 0}
    write(output / 'MATERIALIZED.json', result)
    return result


def install_successor(bundle, preparation):
    """Append absent exact source to a NEW completed preparation, no overwrite.

    Original cloud_prepare copies only environment-plan files, dropping the
    execution manifest/mailbox overlay and four new sources. Call before any
    scientific run; never point this at an old or active frozen preparation.
    """
    bundle, preparation = Path(bundle).resolve(), Path(preparation).resolve()
    index = verify_bundle(bundle)
    final = read(preparation / 'CLOUD_PREPARATION_FINAL.json')
    prepared = read(preparation / 'PREPARED_INPUTS.json')
    package = preparation / 'package'
    if (final['status'] != 'MX_CLOUD_INPUTS_PREPARED' or final['prepared'] != prepared
            or final['execution'] != read(preparation / 'control/EXIT.json')
            or final['execution']['status'] != 'PREPARATION_EXITED'
            or final['execution']['returncode'] != 0 or final['execution']['group_closed'] is not True
            or read(preparation / 'control/GROUP_CLOSED.json')['live_group_members'] != []
            or prepared['package'] != str(package) or (preparation / 'STOP').exists()):
        raise ValueError('Exact completed closed new preparation required')
    if prepared['environment_plan_sha256'] != index['environment_plan']['sha256']:
        raise ValueError('Original environment plan differs')
    sources = sorted((bundle / 'package').rglob('*'))
    missing = []
    for source in sources:
        if not source.is_file(): continue
        target = package / source.relative_to(bundle / 'package')
        if target.exists():
            if target.is_symlink() or ref(target) != ref(source): raise ValueError('Existing prepared byte drift')
        else: missing.append((source, target))
    receipt_path = preparation / 'SUFFIX_SOURCE_ADDITION.json'
    if receipt_path.exists(): raise ValueError('Successor source already installed; no replay')
    for source, target in missing: copy(source, target)
    result = {'schema': 'mx.suffix-source-addition001', 'preparation_receipt_sha256': sha(preparation / 'CLOUD_PREPARATION_FINAL.json'),
              'original_environment_receipts_unchanged': True,
              'added': {target.relative_to(package).as_posix(): ref(target) for _, target in missing},
              'runtime_sources': {name: ref(package / name) for name in ADDED}}
    write(receipt_path, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('build'); p.add_argument('--root', required=True); p.add_argument('--output', required=True)
    p = sub.add_parser('training')
    for field in ('bundle', 'c0', 'c1', 'output'): p.add_argument('--' + field, required=True)
    p = sub.add_parser('install-successor')
    p.add_argument('--bundle', required=True); p.add_argument('--preparation', required=True)
    args = vars(parser.parse_args()); command = args.pop('command')
    result = build(**args) if command == 'build' else (materialize_training(**args) if command == 'training' else install_successor(**args))
    print(json.dumps(result, indent=2))
