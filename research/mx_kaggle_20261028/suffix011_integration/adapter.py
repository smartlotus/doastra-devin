"""Connect proven VM GET restoration to the existing MX remaining18 supervisor.

No allocation, training, native execution, credential acquisition, or retry.
The original offline builder is copied byte for byte beside this standalone CLI.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import signal
import sys
import tarfile
import time

ARCHIVE_SHA = '01e12716ee64eaaa64ab0dd889a5a895507afcf47e3df1cd7c2ae01f1d7357b0'
MANIFEST_SHA = 'd432d6acb5d0616b0b78171f52447c5e9233d702d390c56313d5b92a68a24b65'
BUILDER_SHA = '8ad37b4c1d7dee70950b94f49c3a9a135f6d057c50a11d3dc467d753f32fa525'
TRANSPORT_SHA = '442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1'


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ref(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def write(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def load(path, digest, name):
    path = Path(path)
    if path.is_symlink() or sha(path) != digest:
        raise ValueError('Pinned source differs: ' + name)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def builder():
    return load(Path(__file__).with_name('offline_builder.py'), BUILDER_SHA, 'mx011_offline_builder')


def verify_bundle(path):
    if sha(Path(path) / 'FILES.json') != MANIFEST_SHA:
        raise ValueError('Exact original 144-member bundle required')
    return builder().verify_bundle(path)


def unpack(archive, output):
    """Consume the existing small sealed package; never rebuild the closure."""
    archive, output = Path(archive), Path(output)
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError('Original offline package SHA differs')
    if output.exists():
        raise FileExistsError('Fresh absent bundle destination required')
    with tarfile.open(archive) as source:
        names = set()
        members = source.getmembers()
        for member in members:
            name = PurePosixPath(member.name)
            if (not member.isfile() or name.is_absolute() or '..' in name.parts
                    or ':' in member.name or '\\' in member.name or member.name in names):
                raise ValueError('Unsafe or duplicate bundle member')
            names.add(member.name)
        output.mkdir(parents=True, exist_ok=False)
        for member in members:
            target = output / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as inp, target.open('xb') as out:
                shutil.copyfileobj(inp, out)
    return verify_bundle(output)


@contextmanager
def deadline(seconds):
    if sys.platform != 'linux':
        raise RuntimeError('VM restore requires Linux SIGALRM deadline')
    if type(seconds) is not int or not 0 < seconds <= 900:
        raise ValueError('Explicit restore ceiling 1..900 seconds required')
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError('Existing outer alarm must own restore deadline')
    previous = signal.getsignal(signal.SIGALRM)
    def expired(*unused):
        raise TimeoutError('Finite checkpoint restore deadline reached')
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def restore(api, assets, output):
    """Single GET per arm. Failure retains partial bytes and forbids adoption."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = {}
    started = time.monotonic()
    for arm in ('C0', 'C1'):
        asset = assets[arm]
        target = output / (arm + '.checkpoint')
        with target.open('xb') as stream:
            count = api.verify_bytes(asset['file_id'], asset['sha256'], asset['bytes'], stream)
        # Independently rehash the materialized bytes before original materializer.
        if (type(count) is not int or count != asset['bytes']
                or target.stat().st_size != asset['bytes'] or sha(target) != asset['sha256']):
            raise ValueError('Incomplete or different final250 capsule: ' + arm)
        rows[arm] = dict(file_id=asset['file_id'], generation=asset['generation'],
                         bytes=count, **ref(target))
    receipt = dict(status='EXACT_FINAL250_RESTORED_NO_TRAINING', arms=rows,
                   elapsed_seconds=time.monotonic() - started, provider_writes=0,
                   model_calls=0, training_calls=0, automatic_replay=False)
    write(output / 'RESTORE.json', receipt)
    return receipt


def stage(config, digest):
    """Fresh VM restore + original installer/materializer; does not launch science."""
    if sha(config) != digest:
        raise ValueError('Root-frozen stage configuration SHA required')
    cfg = read(config)
    if cfg['schema'] != 'mx.suffix011.stage001' or cfg['automatic_replay'] is not False:
        raise ValueError('Fresh suffix011 stage specification required')
    index = verify_bundle(cfg['bundle'])
    out = Path(cfg['output'])
    paths = {key: Path(cfg[key]).resolve() for key in
             ('output', 'restore_root', 'training', 'preparation', 'bundle')}
    for a, left in paths.items():
        for b, right in paths.items():
            if a != b and (left == right or left in right.parents):
                raise ValueError('Stage input/output trees must be disjoint')
    for key in ('output', 'restore_root', 'training'):
        if paths[key].exists():
            raise FileExistsError('Fresh destination required: ' + key)
    if sha(cfg['slot']['path']) != cfg['slot']['sha256']:
        raise ValueError('Fresh root-bound slot bytes differ')
    seconds = cfg['restore_seconds']
    if type(seconds) is not int or not 0 < seconds <= 900:
        raise ValueError('Explicit restore ceiling 1..900 seconds required')
    slot = read(cfg['slot']['path'])
    expiry = slot['expires_at_epoch']
    if type(expiry) not in (int, float) or not math.isfinite(expiry) or expiry <= time.time() + seconds:
        raise ValueError('Slot cannot cover complete bounded restore')
    transport = load(cfg['transport_path'], TRANSPORT_SHA, 'mx011_original_drive_transport')
    # Source/preparation validation precedes all provider reads. This original
    # installer changes only absent overlay members, never preparation receipts.
    installed = builder().install_successor(cfg['bundle'], cfg['preparation'])
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'STAGE_OPENED.json', dict(config=ref(config), automatic_replay=False))
    try:
        with deadline(seconds):
            restored = restore(transport.DriveAPI(transport.ShortAuth(cfg['slot']['path'])),
                               index['checkpoint_assets'], cfg['restore_root'])
        materialized = builder().materialize_training(cfg['bundle'],
            restored['arms']['C0']['path'], restored['arms']['C1']['path'], cfg['training'])
        package = Path(cfg['preparation']) / 'package'
        result = dict(status='STAGED_FOR_ROOT_FREEZE_NOT_RUNTIME_ADMITTED',
            stage_config=ref(config), restore=restored, source_addition=installed,
            source_root=str(package.resolve()), preparation=str(paths['preparation']),
            source_manifest=ref(package / 'MX_EXECUTION_PACKET.json'),
            runtime_sources=[ref(package / name) for name in builder().ADDED],
            assessment=ref(Path(cfg['bundle']) / 'ROOT_ASSESSMENT.json'),
            contract=ref(package / 'MX_CONTRACT.json'),
            environment_plan_sha256=index['environment_plan']['sha256'],
            training=str(paths['training']), training_finals=materialized['finals'],
            prefix_evidence=str((Path(cfg['bundle']) / 'prefix').resolve()),
            completed_units=index['completed_units'], units=index['prospective_units'],
            inherited_elapsed_upper_s=index['inherited_elapsed_upper_s'],
            original009_ledger_restored=False, new_optimizer_updates=0,
            supervisor_entry=str(package / 'research/mx_suffix010_continuation_20261027/job_supervisor.py'),
            remaining=['Root-frozen new endpoint, proposal, job and finite supervisor spec',
                       'Live sole host exchange/renewal and resource admission',
                       'Original supervisor validate in actual prepared Linux venv'])
        write(out / 'SUPERVISOR_INPUTS.json', result)
        return result
    except BaseException as exc:
        write(out / 'STAGE_FAILED.json', dict(error_type=type(exc).__name__, automatic_replay=False,
                                             retry_instruction='Reconcile this identity; do not reuse destinations'))
        raise


def freeze(inputs, root_fields, digest, output):
    """Bind stage-generated paths to explicitly supplied root scope/budgets.

    Root fields contain complete `proposal`, original-compatible `job`, and
    supervisor-specific fields. No endpoint, wall, storage or validity default.
    This emits files only; original supervisor validate remains mandatory.
    """
    if sha(root_fields) != digest:
        raise ValueError('Complete root-selected freeze fields SHA required')
    fields, staged = read(root_fields), read(inputs)
    if staged['status'] != 'STAGED_FOR_ROOT_FREEZE_NOT_RUNTIME_ADMITTED':
        raise ValueError('Actual stage output required')
    source = Path(staged['source_root'])
    # Verify every stage-bound source and final before generating references.
    refs = [staged[k] for k in ('source_manifest', 'assessment', 'contract')]
    refs += staged['runtime_sources'] + list(staged['training_finals'].values())
    for item in refs:
        if sha(item['path']) != item['sha256']:
            raise ValueError('Staged input drift')
    accounting_path = source / 'research/mx_kaggle_20261026/private_exchange001/launch010_suffix001/accounting.py'
    accounting = load(accounting_path, next(r['sha256'] for r in staged['runtime_sources']
                                           if Path(r['path']) == accounting_path), 'mx011_accounting')
    accounting.ledger_factory(object, read(staged['assessment']['path']), fields['proposal'])
    out = Path(output).resolve()
    cfg = dict(fields['supervisor'])
    reserved = {'schema', 'automatic_replay', 'assessment', 'contract', 'proposal', 'job',
                'source_root', 'source_manifest', 'runtime_sources', 'preparation',
                'environment_plan_sha256', 'training', 'training_finals', 'prefix_evidence'}
    if set(cfg) & reserved:
        raise ValueError('Supervisor fields may not override stage-derived identity')
    for key in ('wall_seconds', 'publication_seconds', 'stop_grace_seconds', 'close_grace_seconds'):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Explicit finite supervisor bounds required')
    science = cfg['wall_seconds'] - cfg['publication_seconds'] - cfg['close_grace_seconds'] - 10
    if (science <= cfg['stop_grace_seconds'] or fields['proposal']['wall_seconds'] > science
            or cfg['stop_grace_seconds'] < fields['job']['worst_case_safe_boundary_seconds']):
        raise ValueError('Science/publication/STOP windows incompatible')
    if (fields['job']['package_root'] != str(source) or fields['job']['run_root'] != cfg['run_root']
            or fields['job']['endpoint'] != fields['proposal']['endpoint']
            or fields['job']['contract_sha256'] != staged['contract']['sha256']):
        raise ValueError('Root job differs from exact staged successor scope')
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'PROPOSAL.json', fields['proposal'])
    write(out / 'JOB.json', fields['job'])
    cfg.update({key: staged[key] for key in reserved - {'schema', 'automatic_replay', 'proposal', 'job'}})
    cfg.update(schema='mx.remaining18.supervisor001', automatic_replay=False,
               proposal=ref(out / 'PROPOSAL.json'), job=ref(out / 'JOB.json'))
    write(out / 'ROOT_SPEC.json', cfg)
    spec_ref = ref(out / 'ROOT_SPEC.json')
    python = str(Path(staged['preparation']) / 'joint_environment/venv/bin/python')
    entry = staged['supervisor_entry']
    result = dict(status='FROZEN_REQUIRES_ORIGINAL_VALIDATE_NOT_LAUNCHED', spec=spec_ref,
                  root_fields=ref(root_fields), stage_inputs=ref(inputs), cwd=str(source),
                  env_overrides={'PYTHONPATH': str(source), 'PYTHONDONTWRITEBYTECODE': '1'},
                  validate_argv=[python, '-B', entry, 'validate', '--config', spec_ref['path'],
                                 '--sha256', spec_ref['sha256']],
                  supervise_argv=[python, '-B', entry, 'supervise', '--config', spec_ref['path'],
                                  '--sha256', spec_ref['sha256']])
    write(out / 'FREEZE.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('unpack')
    p.add_argument('--archive', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('stage')
    p.add_argument('--config', required=True)
    p.add_argument('--sha256', required=True)
    p = sub.add_parser('freeze')
    p.add_argument('--inputs', required=True)
    p.add_argument('--root-fields', required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'unpack':
        result = unpack(args.archive, args.output)
    elif args.command == 'stage':
        result = stage(args.config, args.sha256)
    else:
        result = freeze(args.inputs, args.root_fields, args.sha256, args.output)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
