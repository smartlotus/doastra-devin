"""Cloud-only bounded environment restore, then the immutable CPU worker."""
from pathlib import Path, PurePosixPath
import ctypes.util
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path('/content/pusht_pool_a160_20261021_v1')
ARCHIVE = Path('/content/pool_a160_package.tar')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def execute(command, name, limit, deadline):
    remaining = min(limit, deadline-time.time()-120)
    if remaining <= 0:
        raise TimeoutError('Original allocation lease exhausted')
    with (ROOT/(name+'.log')).open('x') as output:
        completed = subprocess.run([str(v) for v in command], stdout=output, stderr=subprocess.STDOUT,
            timeout=remaining, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MUJOCO_GL='osmesa',
                PYOPENGL_PLATFORM='osmesa', DEBIAN_FRONTEND='noninteractive',
                PIP_CACHE_DIR=str(ROOT/'pip_cache')))
    if completed.returncode:
        print((ROOT/(name+'.log')).read_text()[-5000:], flush=True)
        raise RuntimeError('Bounded stage failed: '+name)


def main():
    deadline = float(os.environ['PUSHT_POOL_A_LEASE_DEADLINE'])
    expected = os.environ['PUSHT_POOL_A_PACKAGE_SHA']
    resume = os.environ.get('PUSHT_POOL_A_RESUME') == '1'
    if ROOT.exists():
        if not resume:
            raise FileExistsError('No automatic redeployment/retry')
        # Resume uses the existing environment, files and original lease.
        c = json.loads((ROOT/'package/ROUND2_CONTRACT.json').read_text())
        durable = Path('/content/drive/MyDrive/doastra_round2/mainline_pusht')/('pool_'+c['contract_id'][:16])
        code = subprocess.call([str(ROOT/'venv/bin/python'), '-B', '-m', 'pool_a160.worker',
            '--package', str(ROOT/'package'), '--work', str(ROOT/'work'), '--durable', str(durable),
            '--lease-deadline', str(deadline), '--resume'], env=dict(os.environ,
            PYTHONPATH=str(ROOT/'package'), MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa',
            OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1'))
        if code:
            raise RuntimeError('Paused worker successor exited without full admission')
        return
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 13) or platform.machine() != 'x86_64':
        raise RuntimeError('Expected Linux/x86_64/CPython3.13')
    if sha(ARCHIVE) != expected or shutil.disk_usage('/content').free < 96*1024**3:
        raise RuntimeError('Package identity or initial96GiB capacity gate')
    ROOT.mkdir()
    package = ROOT/'package'
    package.mkdir()
    with tarfile.open(ARCHIVE) as packed:
        members = packed.getmembers()
        names = [m.name for m in members]
        if len(set(names)) != len(names) or sum(m.size for m in members) > 64*1024**2:
            raise ValueError('Package cardinality/size')
        for m in members:
            p = PurePosixPath(m.name)
            if not m.isfile() or p.is_absolute() or '..' in p.parts or '\\' in m.name or ':' in m.name:
                raise ValueError('Unsafe source member')
            target = package.joinpath(*p.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with packed.extractfile(m) as src, target.open('xb') as out:
                shutil.copyfileobj(src, out)
    c = json.loads((package/'ROUND2_CONTRACT.json').read_text())
    durable = Path('/content/drive/MyDrive/doastra_round2/mainline_pusht')/('pool_'+c['contract_id'][:16])
    if durable.exists():
        raise RuntimeError('Existing/unknown version owner; never duplicate dispatch')
    sys.path.insert(0, str(package))
    from pool_a160.storage_prepare import drive_probe, save_native_environment
    drive_probe(durable.parent, c, ROOT)
    env_archive = Path(c['environment_archive'])
    if not env_archive.is_file() or sha(env_archive) != c['environment_archive_sha256']:
        raise ValueError('Existing immutable wheelhouse archive missing/changed; no rebuild')
    sources = durable.parent/'sources'/expected
    sources.mkdir(parents=True, exist_ok=True)
    saved_package = sources/'SOURCE_PACKAGE.tar'
    if not saved_package.exists():
        shutil.copyfile(ARCHIVE, saved_package)
    if saved_package.stat().st_size != ARCHIVE.stat().st_size or sha(saved_package) != expected:
        raise ValueError('Immutable Drive source package readback mismatch')
    saved_contract = sources/'CONTRACT.json'
    if not saved_contract.exists():
        shutil.copyfile(package/'ROUND2_CONTRACT.json', saved_contract)
    if saved_contract.read_bytes() != (package/'ROUND2_CONTRACT.json').read_bytes():
        raise ValueError('Immutable Drive source contract differs')
    commit = sources/'COMMITTED.json'
    source_receipt = dict(source_package_sha256=expected, bytes=saved_package.stat().st_size,
        contract_id=c['contract_id'], persistence_tier='DRIVE_MOUNT_READBACK')
    if not commit.exists():
        with commit.open('x') as out:
            json.dump(source_receipt, out, indent=2)
    elif json.loads(commit.read_text()) != source_receipt:
        raise ValueError('Existing source commit differs')
    wheels = ROOT/'reused_wheels'
    wheels.mkdir()
    # Restore only the two needed distributions from the verified existing
    # wheelhouse. Do not rebuild or reinstall the unrelated Torch/model stack.
    with tarfile.open(env_archive) as packed:
        selected = [m for m in packed.getmembers() if m.isfile() and
                    (Path(m.name).name.lower().startswith('numpy-2.2.6-') or
                     Path(m.name).name.lower().startswith('pillow-11.3.0-')) and m.name.endswith('.whl')]
        if len(selected) != 2:
            raise ValueError('Pinned NumPy/Pillow wheels not found uniquely in verified archive')
        for m in selected:
            with packed.extractfile(m) as src, (wheels/Path(m.name).name).open('xb') as out:
                shutil.copyfileobj(src, out)
    execute([sys.executable, '-m', 'venv', '--without-pip', ROOT/'venv'], 'create_venv', 60, deadline)
    py = ROOT/'venv/bin/python'
    execute([sys.executable, '-m', 'pip', '--python', py, 'install', '--no-index', '--no-deps',
             *sorted(wheels.glob('*.whl'))], 'restore_numpy_pillow', 120, deadline)
    # The previous small native-only environment was not archived. Restore its
    # exact recorded native versions using binary wheels, capture the new lock,
    # and require original library SHA + saved-state exact RGB qualification.
    execute([sys.executable, '-m', 'pip', '--python', py, 'install', '--only-binary=:all:',
             'mujoco==3.3.7', 'PyOpenGL==3.1.10', 'glfw==2.11.0'], 'restore_native_versions', 300, deadline)
    execute([sys.executable, '-m', 'pip', '--python', py, 'check'], 'pip_check', 60, deadline)
    if ctypes.util.find_library('OSMesa') is None:
        execute(['apt-get', 'update', '-qq'], 'apt_index', 180, deadline)
        execute(['apt-get', 'install', '-y', '--no-install-recommends', 'libosmesa6'], 'osmesa', 180, deadline)
    execute([sys.executable, '-m', 'pip', '--python', py, 'freeze', '--all'], 'native_environment_lock', 60, deadline)
    save_native_environment(ROOT, py, durable.parent, execute, deadline)
    remaining = deadline-time.time()-90
    if remaining <= 0:
        raise TimeoutError('No remaining worker lease')
    print('Environment restored; starting audit-first finite worker. No model training.', flush=True)
    env = dict(os.environ, PYTHONPATH=str(package), MUJOCO_GL='osmesa', PYOPENGL_PLATFORM='osmesa',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    log = ROOT/'worker_stdout.log'
    with log.open('x') as out:
        child = subprocess.Popen([str(py), '-B', '-m', 'pool_a160.worker', '--package', str(package),
            '--work', str(ROOT/'work'), '--durable', str(durable), '--lease-deadline', str(deadline)],
            env=env, stdout=out, stderr=subprocess.STDOUT)
        print(json.dumps(dict(event='POOL_A160_WORKER_STARTED', pid=child.pid,
            contract_id=c['contract_id'], durable=str(durable), lease_deadline=deadline)), flush=True)
        try:
            code = child.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            # Only this new version's child is stopped at its own hard lease.
            child.terminate()
            child.wait(timeout=30)
            raise
    print(log.read_text()[-5000:], flush=True)
    print(json.dumps(dict(event='POOL_A160_WORKER_EXIT', exit_code=code, durable=str(durable))), flush=True)
    if code:
        raise RuntimeError('Version stopped before data admission; retain all evidence')


if __name__ == '__main__':
    main()
