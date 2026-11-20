"""CONTRACT090 O1-O5 run script: preflight, base snapshot, one install, proofs.

This is the implementation the contract named only as "run script". It performs the
mutation and its own verification, and refuses loudly everywhere else.

It cannot currently execute: CONTRACT090 is DRAFT_NOT_FROZEN_NOT_ADMITTED_NOT_EXECUTED
and admission requires a Root receipt bound to the exact contract and probe hashes, so
``admit`` raises before any mutation. That refusal is the designed behaviour, not a
stub: authoring this file is what makes the line admissible at all, and the probe in
probe090.py covers only O6-O8.

Platform rules follow the contract: Linux CPython 3.13, isolated, offline install from
the mounted four-wheel overlay, exactly one pip invocation, and the base environment
proven byte-invariant afterwards. Overrunning a cap is a failure, never an extension.
"""
from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .probe090 import (CONTRACT_PATH, Refuse, contract, overlay_digest, sha, write_once)

EXPECTED_BASE_MANIFEST_SHA = '008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c'
ROOT_BASE_MANIFEST = (Path(__file__).resolve().parents[2]
                      / '.runtime/b2_byte_readback083/env/manifest.json')
MOUNTED_MEMBERS = ('overlay.lock',
                   'transformers-4.57.6-py3-none-any.whl',
                   'tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
                   'num2words-0.5.14-py3-none-any.whl',
                   'docopt-0.6.2-py2.py3-none-any.whl')
ADMITTED_CONTRACT_STATUS = 'FROZEN_ADMITTED_ROOT_RECEIPT_ISSUED'


def download_refuse(error, stage):
    """Classify a retrieval failure instead of letting it crash the stage."""
    observed = getattr(error, 'output', None) or getattr(error, 'stderr', None) or ''
    raise Refuse('RETRIEVAL_TIMEOUT' if isinstance(error, subprocess.TimeoutExpired)
                 else 'RETRIEVAL_FAILED', 'read-only retrieval did not complete: ' + stage,
                 error_type=type(error).__name__,
                 detail=str(error)[:200],
                 partial_output=str(observed)[:200],
                 automatic_replay=False)


def admit(receipt_path: Path):
    """Refuse everything until Root freezes and admits this exact contract."""
    document_full = contract()
    if document_full['status'] != ADMITTED_CONTRACT_STATUS:
        raise Refuse('CONTRACT_NOT_ADMITTED',
                     'CONTRACT090 must be frozen and admitted before O1-O5 may run',
                     status=document_full['status'])
    receipt = json.loads(Path(receipt_path).read_bytes())
    if receipt.get('authorized') is not True or receipt.get('contract_sha256') != sha(CONTRACT_PATH):
        raise Refuse('RECEIPT_BINDING', 'receipt does not bind this contract',
                     keys=sorted(receipt))
    return receipt


def require_stop_absent(stop_file):
    if stop_file is not None and Path(stop_file).exists():
        raise Refuse('STOP_PRESENT', 'STOP observed before a mutating stage',
                     stop_file=str(stop_file))


def check_interpreter():
    """Gates 1-3 of the contract's interpreter requirement."""
    info = {'system': platform.system(), 'implementation': sys.implementation.name,
            'version': platform.python_version(), 'isolated': bool(sys.flags.isolated),
            'executable': sys.executable, 'libc': list(platform.libc_ver()),
            'pip_spec': importlib.util.find_spec('pip') is not None}
    if info['system'] != 'Linux':
        raise Refuse('ENVIRONMENT', 'this stage requires the admitted Linux job', **info)
    if info['implementation'] != 'cpython':
        raise Refuse('ENVIRONMENT', 'CPython required', **info)
    if tuple(int(x) for x in info['version'].split('.')[:2]) != (3, 13):
        raise Refuse('ENVIRONMENT', 'CPython 3.13 required', **info)
    if not info['isolated']:
        raise Refuse('ENVIRONMENT', 'isolated interpreter (-I) required', **info)
    if not info['pip_spec']:
        raise Refuse('ENVIRONMENT', 'pip must already be present; no bootstrap is licensed', **info)
    major, minor = (int(x) for x in (info['libc'][1] or '0.0').split('.')[:2])
    if (major, minor) < (2, 17):
        raise Refuse('ENVIRONMENT', 'glibc below the 2.17 wheel floor', **info)
    return info


def check_mount(mount_dir: Path):
    """Exactly the five frozen transport files, each matching its contract identity."""
    wheels = contract()['frozen_inputs']['wheels']
    lock = contract()['frozen_inputs']['lock']
    expected = {w['filename']: {'bytes': w['bytes'], 'sha256': w['sha256']} for w in wheels}
    expected['overlay.lock'] = {'bytes': lock['bytes'], 'sha256': lock['sha256']}
    found = sorted(p.name for p in Path(mount_dir).iterdir() if p.is_file())
    if found != sorted(MOUNTED_MEMBERS):
        raise Refuse('MOUNT_INVENTORY', 'mount differs from the five frozen transport files',
                     found=found)
    observed = {name: {'bytes': (Path(mount_dir) / name).stat().st_size,
                       'sha256': sha(Path(mount_dir) / name)} for name in found}
    for name, identity in observed.items():
        if identity != expected[name]:
            raise Refuse('MOUNT_HASH_MISMATCH', 'mounted bytes differ from the contract',
                         name=name, observed=identity, expected=expected[name])
    return observed


def check_disk(target_dir: Path):
    budget = contract()['budget']['disk']
    probe = Path(target_dir)
    # Measure on the nearest directory that actually exists: the install target must
    # be absent, so its own path cannot be the argument to disk_usage.
    ancestor = probe.parent if probe.parent.exists() else probe
    while not ancestor.exists() and ancestor != ancestor.parent:
        ancestor = ancestor.parent
    free = shutil.disk_usage(ancestor).free
    if probe.exists():
        raise Refuse('TARGET_EXISTS', 'install target must not exist beforehand',
                     target=str(probe))
    if free < budget['free_bytes_required_before_install']:
        raise Refuse('DISK_FLOOR', 'insufficient free space for the frozen footprint',
                     free_bytes=free, required_bytes=budget['free_bytes_required_before_install'])
    return {'free_bytes_before_install': free,
            'required_bytes': budget['free_bytes_required_before_install'],
            'retained_floor_bytes': budget['retained_free_bytes_floor_after_install']}


def snapshot_versions():
    """Distributions visible without the overlay on sys.path."""
    found = {}
    for distribution in importlib.metadata.distributions():
        name = (distribution.metadata.get('Name') or '').strip().lower().replace('_', '-')
        if name:
            found.setdefault(name, distribution.version)
    return found


def base_manifest_check():
    path = ROOT_BASE_MANIFEST
    if sha(path) != EXPECTED_BASE_MANIFEST_SHA:
        raise Refuse('BASE_IDENTITY', 'base manifest is not the byte-frozen identity',
                     observed=sha(path), expected=EXPECTED_BASE_MANIFEST_SHA)
    frozen = json.loads(Path(path).read_text(encoding='utf-8'))
    present = snapshot_versions()
    for name in contract()['frozen_inputs']['base_environment_manifest']['must_not_contain']:
        if name in present:
            raise Refuse('BASE_POLLUTED', 'overlay distribution already present in the base',
                         name=name, version=present[name])
    return frozen


def install(mount_dir: Path, target_dir: Path, log_path: Path, *, runner=subprocess.run):
    """O3: exactly one offline pip invocation, nothing else."""
    budget = contract()['budget']
    argv = [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-compile',
            '--require-hashes', '--no-cache-dir', '--disable-pip-version-check', '--no-input',
            '--no-warn-script-location', '--find-links', str(Path(mount_dir).resolve()),
            '--target', str(Path(target_dir).resolve()),
            '-r', str((Path(mount_dir) / 'overlay.lock').resolve())]
    started = time.monotonic()
    try:
        result = runner(argv, capture_output=True, text=True,
                        timeout=budget['wall_clock']['install_seconds_max'])
    except Exception as error:
        download_refuse(error, 'install')
    elapsed = round(time.monotonic() - started, 3)
    log = (result.stdout or '') + (result.stderr or '')
    if result.returncode != 0:
        raise Refuse('INSTALL_FAILED', 'pip exited non-zero; no retry is licensed',
                     returncode=result.returncode, elapsed_seconds=elapsed)
    lowered = log.lower()
    for marker in ('downloading', 'fetching', ' Looking in indexes:', 'index url'):
        if marker.lower() in lowered:
            raise Refuse('INSTALL_NETWORK_EVIDENCE', 'install log shows network resolution',
                         marker=marker, elapsed_seconds=elapsed)
    if elapsed > budget['wall_clock']['install_seconds_max']:
        raise Refuse('INSTALL_TIMEOUT', 'install exceeded its cap', elapsed_seconds=elapsed)
    Path(log_path).write_text(log, encoding='utf-8')
    return {'argv': argv, 'returncode': result.returncode, 'elapsed_seconds': elapsed,
            'invocations': 1, 'log_sha256': sha(log_path)}


def invariance(before, after, frozen):
    """O4: the base must be untouched by the overlay install."""
    preserved = contract()['frozen_inputs']['base_environment_manifest']['preserved_exact_versions']
    eight = {name: {'expected': pin, 'found': after.get(name, 'ABSENT'),
                    'equal': after.get(name) == pin} for name, pin in sorted(preserved.items())}
    if any(not row['equal'] for row in eight.values()):
        raise Refuse('EIGHT_CHANGED', 'a preserved base version differs after install',
                     changed={k: v for k, v in eight.items() if not v['equal']})
    names = sorted(frozen['versions'])
    missing = [n for n in names if n not in after]
    drift = {n: (frozen['versions'][n], after[n]) for n in names
             if n in after and after[n] != frozen['versions'][n]}
    if missing or drift:
        raise Refuse('BASE_DRIFT', 'base distribution set changed', missing=missing, drift=drift)
    polluted = [n for n in contract()['frozen_inputs']['base_environment_manifest']['must_not_contain']
                if n in after]
    if polluted:
        raise Refuse('OVERLAY_LEAKED_INTO_BASE', 'overlay distribution resolved in the base',
                     names=polluted)
    return {'distributions_before': len(before), 'distributions_after': len(after),
            'base_names_compared': len(names), 'eight': eight}


def overlay_identity(target_dir: Path):
    """O5: four distributions, bounded tree digest, no symlinks, caps respected."""
    target = Path(target_dir)
    tops = sorted(p.name for p in target.iterdir())
    dists = sorted(p.name.split('-')[0] for p in target.glob('*.dist-info'))
    if len(dists) != 4:
        raise Refuse('OVERLAY_INVENTORY', 'expected exactly four installed distributions',
                     found=dists)
    links = [str(p) for p in target.rglob('*') if p.is_symlink()]
    if links:
        raise Refuse('SYMLINK_PRESENT', 'overlay contains symlinks', found=links[:5])
    files = [p for p in target.rglob('*') if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    if total > 400_000_000 or len(files) > 20_000:
        raise Refuse('OVERLAY_CAP', 'overlay exceeded its byte or file cap',
                     bytes=total, files=len(files))
    return {'top_level': tops, 'distributions': dists, 'files': len(files), 'bytes': total,
            'tree_digest': overlay_digest(target)}


def records_check(target_dir: Path):
    """Verify each installed wheel RECORD against the tree that pip produced."""
    outcome = {}
    for info in Path(target_dir).glob('*.dist-info'):
        record = info / 'RECORD'
        if not record.is_file():
            raise Refuse('RECORD_ABSENT', 'distribution has no RECORD', name=info.name)
        listed, missing = 0, []
        for line in record.read_text(encoding='utf-8').splitlines():
            name = line.split(',')[0]
            if not name or name.endswith('RECORD'):
                continue
            listed += 1
            if not (Path(target_dir) / name).exists():
                missing.append(name)
        outcome[info.name] = {'listed': listed, 'missing': len(missing),
                              'sample_missing': missing[:3]}
        if missing:
            raise Refuse('RECORD_MISMATCH', 'RECORD lists files that are absent',
                         name=info.name, missing=missing[:5])
    return outcome


def run(mount_dir: Path, target_dir: Path, evidence_dir: Path, receipt_path: Path,
        stop_file=None):
    admit(receipt_path)
    require_stop_absent(stop_file)
    evidence = Path(evidence_dir)
    evidence.mkdir(parents=True, exist_ok=False)
    write_once(evidence / 'RECEIPT_CHECK.json', {'status': 'ADMITTED'})
    write_once(evidence / 'RUNTIME.json', check_interpreter())
    write_once(evidence / 'MOUNT.json', check_mount(mount_dir))
    write_once(evidence / 'DISK.json', check_disk(target_dir))
    frozen = base_manifest_check()
    write_once(evidence / 'SOURCE.json', {'base_manifest_sha256': EXPECTED_BASE_MANIFEST_SHA,
                                          'contract_id': frozen['contract_id']})
    write_once(evidence / 'OFFLINE.json', {'no_index': True, 'no_deps': True,
                                           'require_hashes': True, 'network_licensed': False})
    before = snapshot_versions()
    write_once(evidence / 'BASE_ENV.json', before)
    record = install(mount_dir, target_dir, evidence / 'INSTALL.log')
    write_once(evidence / 'INSTALL.json', record)
    require_stop_absent(stop_file)
    after = snapshot_versions()
    write_once(evidence / 'AFTER_ENV_BASE.json', after)
    proof = invariance(before, after, frozen)
    write_once(evidence / 'EIGHT.json', proof['eight'])
    write_once(evidence / 'MANIFEST_CHECK.json', proof)
    write_once(evidence / 'RECORD_CHECK.json', records_check(target_dir))
    write_once(evidence / 'OVERLAY.json', overlay_identity(target_dir))
    return {'status': 'O1_TO_O5_COMPLETE_PROBE090_STILL_REQUIRED',
            'gpu_calls': 0, 'model_constructions': 0, 'forwards': 0, 'install_invocations': 1}
