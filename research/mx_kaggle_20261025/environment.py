"""MX-only joint environment restoration; never dispatch a scientific child.

The admitted cloud supervisor supplies command(argv, log, env) -> exit code and stop().
It owns command deadlines and process closeout. This module cannot allocate a VM.
"""
import ctypes.util
import json
import os
from pathlib import Path
import shutil
import sys

from research.pusht_dataset192_cloud_20261022.common import sha, unpack
from research.pusht_formal_eval_20261024.ledger import durable_new
from research.pusht_formal_eval_20261024.restore_environment import (
    TRAINING_SHA, NATIVE_SHA, install_command, native_command,
    native_lock_without_fsspec,
)

CONTRACT_SHA = 'f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd'
PACKET_SHA = 'a6d8dc3a7c5fdf19b1f1344730852ead63351777a8ee94f6ed5f45c8193346a1'
NATIVE_METADATA_SHA = 'baad7f0f5a91f69029e920cab4bcee7847db7560b827d1dc65eff5e832b5727f'
ARCHIVES = {'training': {'bytes': 4531578880, 'sha256': TRAINING_SHA},
            'native': {'bytes': 34088960, 'sha256': NATIVE_SHA}}
CHILD_ENV = {'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa',
             'PYTHONDONTWRITEBYTECODE': '1', 'PIP_NO_INDEX': '1',
             'HF_HUB_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}


def read(path):
    return json.loads(Path(path).read_bytes())


def inside(root, name):
    from pathlib import PurePosixPath
    p = PurePosixPath(name)
    if (not name or p.is_absolute() or '..' in p.parts or ':' in name
            or '\\' in name or p.as_posix() != name):
        raise ValueError('Portable relative file required')
    target = (root / name).resolve()
    target.relative_to(root.resolve())
    return target


def verify_packet(packet, expected_plan_sha):
    packet = Path(packet).resolve()
    if not isinstance(expected_plan_sha, str) or len(expected_plan_sha) != 64 or sha(packet / 'MX_ENVIRONMENT.json') != expected_plan_sha:
        raise ValueError('Caller-frozen MX environment plan SHA required')
    plan = read(packet / 'MX_ENVIRONMENT.json')
    if (plan['original_source_packet_sha256'] != PACKET_SHA
            or plan['contract_sha256'] != CONTRACT_SHA
            or plan['archives'] != ARCHIVES):
        raise ValueError('Original MX environment binding required')
    for name, ref in plan['files'].items():
        path = inside(packet, name)
        if path.stat().st_size != ref['bytes'] or sha(path) != ref['sha256']:
            raise ValueError('MX environment source or input differs: ' + name)
    import inspect
    for source in (__file__, inspect.getfile(unpack), inspect.getfile(durable_new), inspect.getfile(install_command)):
        source = Path(source)
        relative = source.as_posix().split('/research/', 1)[-1]
        if sha(source) != plan['files']['research/' + relative]['sha256']:
            raise ValueError('Executing MX environment source differs')
    if sha(packet / 'MX_CONTRACT.json') != CONTRACT_SHA:
        raise ValueError('Original MX scientific contract differs')
    contract = read(packet / 'MX_CONTRACT.json')
    ref = contract['prefix']['native_environment']
    metadata_path = inside(packet, ref['path'])
    if sha(metadata_path) != ref['sha256'] or metadata_path.stat().st_size != ref['bytes']:
        raise ValueError('Original MX native metadata differs')
    archive_metadata = packet / 'MX_NATIVE_ARCHIVE.json'
    if sha(archive_metadata) != NATIVE_METADATA_SHA:
        raise ValueError('Original native archive metadata differs')
    return read(metadata_path), read(archive_metadata)


def require_runtime():
    # MX prefix does not execute the unrelated ACT-TIME exact-sys.version gate.
    if (sys.platform != 'linux' or sys.implementation.name != 'cpython'
            or sys.version_info[:2] != (3, 13)):
        raise ValueError('MX locked wheelhouse requires Linux CPython 3.13')
    if ctypes.util.find_library('OSMesa') is None:
        raise ValueError('MX requires installed libOSMesa; no system installation here')


def copy_archive(source, target, ref):
    source, target = Path(source), Path(target)
    if not source.is_file() or source.stat().st_size != ref['bytes']:
        raise ValueError('Mounted original environment archive size differs')
    with source.open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src, dst, 8 * 1024**2)
    if target.stat().st_size != ref['bytes'] or sha(target) != ref['sha256']:
        raise ValueError('Mounted original environment archive hash differs')


def check_source(metadata):
    expected = dict(metadata['versions'], torch='2.10.0+cu128',
                    torchvision='0.25.0+cu128', lerobot='0.4.4', fsspec='2026.2.0')
    return ("import sys,json,hashlib,importlib.metadata as md\nfrom pathlib import Path\n"
            "import mujoco\nassert sys.platform=='linux' and sys.version_info[:2]==(3,13)\n"
            "expected=" + repr(expected) + "\n"
            "actual={k:md.version(k) for k in expected}\nassert actual==expected,actual\n"
            "assert hashlib.sha256((Path(mujoco.__file__).parent/'libmujoco.so.3.3.7')"
            ".read_bytes()).hexdigest()==" + repr(metadata['mujoco_library_sha256']) + "\n"
            "print(json.dumps(dict(actual_python=sys.version,source_python="
            + repr(metadata['python']) + ",versions=actual,native_calls=0)))\n")


def restore(packet, base, training_archive, native_archive, *, expected_plan_sha, command, stop):
    """Use verified mounted archives and a bounded, owner-controlled command runner."""
    metadata, native_metadata = verify_packet(packet, expected_plan_sha)
    require_runtime()
    if not callable(command) or not callable(stop):
        raise ValueError('Admitted supervisor command and STOP callbacks required')
    base = Path(base).resolve()
    if not base.is_dir():
        raise ValueError('Existing supervisor-owned work directory required')
    if shutil.disk_usage(base).free < 3 * sum(r['bytes'] for r in ARCHIVES.values()) + 8 * 1024**3:
        raise ValueError('Insufficient joint environment restore storage')
    stop()
    target = base / 'joint_environment'
    target.mkdir(exist_ok=False)
    durable_new(target / 'INTENT.json', dict(contract_sha256=CONTRACT_SHA,
        source_python=metadata['python'], actual_python=sys.version,
        model_constructions=0, optimizer_updates=0, native_calls=0))
    env = dict(os.environ, **CHILD_ENV)
    try:
        for name, source in [('training', training_archive), ('native', native_archive)]:
            stop()
            archive = target / (name + '.tar')
            copy_archive(source, archive, ARCHIVES[name])
            stop()
            unpack(archive, target / name, ARCHIVES[name]['bytes'])
        training, native = target / 'training', target / 'native'
        if sha(native / 'manifest.json') != native_metadata['manifest_sha256']:
            raise ValueError('Original native manifest differs')
        for row in read(native / 'manifest.json')['assets']:
            path = inside(native, row['path'])
            if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
                raise ValueError('Original native wheel or lock differs')
        derived = target / 'native_compatible.lock'
        derived.write_text(native_lock_without_fsspec((native / 'requirements.lock').read_text()), encoding='utf8')
        python = target / 'venv/bin/python'  # Preserve venv invocation, never resolve this symlink.
        with (target / 'install.log').open('xb') as log:
            def run(argv):
                stop()
                code = command(list(map(str, argv)), log, env)
                if type(code) is not int or code != 0:
                    raise RuntimeError('Environment command did not confirm successful exit')
                stop()
            run([sys.executable, '-m', 'venv', '--without-pip', target / 'venv'])
            run(install_command(python, training))
            check = [python, '-c', "import importlib.metadata as m;assert m.version('fsspec')=='2026.2.0'"]
            run(check)
            run(native_command(python, native, derived))
            run(check)
            run([sys.executable, '-m', 'pip', '--python', python, 'check'])
            probe = target / 'CHECK_ENVIRONMENT.py'
            probe.write_text(check_source(metadata), encoding='utf8')
            run([python, '-B', probe])
        result = dict(status='MX_JOINT_ENVIRONMENT_RESTORED_NATIVE_PREFIX_REQUIRED',
            python=str(python), child_environment=CHILD_ENV,
            source_python=metadata['python'], actual_python=sys.version,
            contract_sha256=CONTRACT_SHA, archives=ARCHIVES,
            model_constructions=0, optimizer_updates=0, native_calls=0,
            formal_execution_admitted=False)
        durable_new(target / 'RESTORED.json', result)
        return result
    except BaseException as error:
        durable_new(target / 'FAILED.json', dict(error_type=type(error).__name__,
            formal_execution_admitted=False, automatic_retry=False))
        raise
