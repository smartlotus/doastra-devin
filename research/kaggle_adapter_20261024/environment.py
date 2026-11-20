"""Restore the original wheelhouse into an isolated Kaggle interpreter.

No cloud credentials, network installation, allocation, or scientific calls.
The host pins the manifest hash only after verifying the original archive SHA.
"""
import hashlib
import json
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
import time


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_assets(root, expected_manifest_sha):
    root = Path(root).resolve()
    manifest = root / 'manifest.json'
    if sha(manifest) != expected_manifest_sha:
        raise ValueError('Original environment manifest differs')
    data = json.loads(manifest.read_text())
    seen = set()
    for row in data['assets']:
        name = row['relative_path']
        relative = PurePosixPath(name)
        if (relative.is_absolute() or '..' in relative.parts or ':' in name
                or '\\' in name or relative.as_posix() != name or name in seen):
            raise ValueError('Unsafe or duplicate environment member')
        seen.add(name)
        target = root.joinpath(*relative.parts)
        target.resolve().relative_to(root)
        if target.is_symlink() or not target.is_file():
            raise ValueError('Regular environment file required')
        if target.stat().st_size != row['size_bytes'] or sha(target) != row['sha256']:
            raise ValueError('Original wheelhouse asset differs')
    if 'linux_requirements.lock' not in seen or not any(n.startswith('wheels/') for n in seen):
        raise ValueError('Original lock and wheels required')
    return len(seen)


def prepare(root, destination, manifest_sha, specification):
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 13):
        raise ValueError('Original Linux CPython3.13 wheelhouse required')
    root, destination = Path(root).resolve(), Path(destination).absolute()
    # Never resolve the venv interpreter symlink: its invocation path selects it.
    destination.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    def save(name, value):
        with (destination / name).open('x') as stream:
            json.dump(value, stream, indent=2)
    def command(name, args):
        if (destination / 'STOP').exists():
            raise RuntimeError('STOP before environment operation')
        remaining = 1800 - (time.monotonic() - start)
        if remaining <= 0:
            raise TimeoutError('Environment preparation budget exhausted')
        save(name + '_INTENT.json', {'argv': list(map(str, args))})
        with (destination / (name + '.log')).open('xb') as log:
            result = subprocess.run(list(map(str, args)), stdout=log,
                stderr=subprocess.STDOUT, timeout=remaining,
                env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PIP_NO_INDEX='1',
                         HF_HUB_OFFLINE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8'))
        save(name + '_EXIT.json', {'returncode': result.returncode})
        result.check_returncode()
        if (destination / 'STOP').exists():
            raise RuntimeError('STOP after closed environment operation')
    try:
        count = verify_assets(root, manifest_sha)
        save('ASSETS.json', {'manifest_sha256': manifest_sha, 'verified_assets': count})
        python = destination / 'venv/bin/python'
        command('CREATE', [sys.executable, '-m', 'venv', '--without-pip', destination / 'venv'])
        command('INSTALL', [sys.executable, '-m', 'pip', '--python', python,
            'install', '--no-index', '--require-hashes', '--find-links', root / 'wheels',
            '-r', root / 'linux_requirements.lock'])
        command('CHECK', [sys.executable, '-m', 'pip', '--python', python, 'check'])
        save('EXPECTED.json', specification)
        code = '''import json,hashlib,importlib.metadata, pathlib,sys
p=pathlib.Path(sys.argv[1]); s=json.loads((p/'EXPECTED.json').read_text())
versions={k:importlib.metadata.version(k) for k in s['versions']}
assert versions==s['versions'],versions
d=importlib.metadata.distribution('lerobot')
root=pathlib.Path(d.locate_file('lerobot')).resolve()
for name,expected in s['lerobot_source_hashes'].items():
    f=(root/name).resolve();f.relative_to(root)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==expected,name
with (p/'DEPENDENCIES.json').open('x') as f:
    json.dump(dict(versions=versions,lerobot_files=len(s['lerobot_source_hashes']),python=sys.version,scientific_calls=0),f,indent=2)
'''
        command('IDENTITY', [python, '-B', '-c', code, destination])
        save('READY.json', {'status': 'ORIGINAL_DEPENDENCIES_VERIFIED_GPU_QUALIFICATION_PENDING',
                           'python': str(python), 'scientific_calls': 0})
        return python
    except BaseException as exc:
        save('FAILED.json', {'error_type': type(exc).__name__, 'scientific_calls': 0})
        raise
