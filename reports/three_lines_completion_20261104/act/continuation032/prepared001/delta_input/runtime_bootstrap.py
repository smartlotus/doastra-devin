import hashlib, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path, PurePosixPath

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def mount(ref):
    return Path('/kaggle/input/datasets') / ref.rsplit('/', 1)[0]

def checked(path, row):
    if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
        raise ValueError('Input bytes differ')

def child(payload):
    home = Path(payload['home'])
    base = Path(payload['config']['worker_base'])
    inp = mount(payload['input_ref'])
    runtime = home / 'runtime'
    runtime.mkdir()
    env = dict(os.environ)
    for key in list(env):
        if key.startswith('PYTHON') or key in ('LD_PRELOAD', 'LD_LIBRARY_PATH'):
            env.pop(key)
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', PIP_NO_INDEX='1', PIP_DISABLE_PIP_VERSION_CHECK='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    log = (home / 'setup.private.log').open('xb')

    def run(args, e=None):
        subprocess.run(list(map(str, args)), env=e or env, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    assets = mount(payload['runtime_ref'])
    for name, row in payload['runtime_files'].items():
        p = assets / name
        checked(p, row)
        if name.endswith('.deb'):
            run(['dpkg-deb', '--extract', p, runtime])
    hook = runtime / 'usr/lib/python3.13/sitecustomize.py'
    original = runtime / 'etc/python3.13/sitecustomize.py'
    if not hook.is_symlink() or str(hook.readlink()) != '/etc/python3.13/sitecustomize.py' or original.read_bytes() != b'':
        raise ValueError('Original runtime hook differs')
    hook.unlink()
    hook.symlink_to('../../../etc/python3.13/sitecustomize.py')
    exact = runtime / 'usr/bin/python3.13'
    if sha(exact) != payload['binary_sha256']:
        raise ValueError('Exact interpreter binary differs')
    env['LD_LIBRARY_PATH'] = str(runtime / 'usr/lib/x86_64-linux-gnu')
    base_env = dict(env, PYTHONHOME=str(runtime / 'usr'))
    venv = home / 'venv'
    run([exact, '-I', '-m', 'venv', '--without-pip', venv], base_env)
    python = venv / 'bin/python'
    run([python, '-I', '-m', 'ensurepip', '--default-pip'])
    training = mount(payload['training_ref'])
    if sha(training / 'manifest.json') != payload['training_manifest_sha256']:
        raise ValueError('Training manifest differs')
    lock = home / 'requests.lock'
    lines = []
    for row in payload['requests_wheels']:
        path = training / 'wheels' / row['filename']
        checked(path, row)
        lines.append(str(path) + ' --hash=sha256:' + row['sha256'])
    lock.write_text('\n'.join(lines) + '\n')
    run([python, '-m', 'pip', 'install', '--no-index', '--no-deps', '--require-hashes', '-r', lock])
    run([python, '-B', '-c', 'import sys,requests;assert sys.version==' + repr(payload['exact_python'])])
    env.update(PYTHONPATH=str(base), PYTHONSAFEPATH='1', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa')
    log.close()
    os.execve(str(python), [str(python), '-B', str(Path(payload['input']) / 'entry.py'), 'restore', '--payload', payload['payload_path']], env)
import argparse
p = argparse.ArgumentParser()
p.add_argument('--payload', required=True)
a = p.parse_args()
child(json.loads(Path(a.payload).read_bytes()))
