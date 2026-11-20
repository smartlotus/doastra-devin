"""Small Drive admission probe and immediate native environment preservation."""
from pathlib import Path
import email
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def exclusive(path, value):
    with Path(path).open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())


def drive_probe(drive, c, local):
    if not Path(drive).is_dir():
        raise FileNotFoundError('Actual mounted mainline Drive directory required')
    folder = Path(drive)/'storage_probes'
    folder.mkdir(exist_ok=True)
    body = dict(contract_id=c['contract_id'], session=c['session'],
        endpoint=os.environ['PUSHT_POOL_A_ENDPOINT'], host=platform.node(), requested_wall=time.time())
    path = folder/(c['contract_id'][:16]+'_'+str(time.time_ns())+'.json')
    payload = (json.dumps(body, sort_keys=True)+'\n').encode()
    with path.open('xb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    if path.read_bytes() != payload:
        raise ValueError('Small Drive write/close/readback differs')
    receipt = dict(status='PASS_SMALL_DRIVE_MOUNT_WRITE_READBACK', object=str(path),
        bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(), identity=body,
        drive_free_bytes=shutil.disk_usage(drive).free,
        evidence_level='DRIVE_MOUNT_READBACK_NOT_PROVIDER', native_calls=0)
    exclusive(path.with_suffix('.COMMITTED.json'), receipt)
    exclusive(Path(local)/'DRIVE_PROBE.json', receipt)
    return receipt


def save_native_environment(root, py, drive, execute, deadline):
    root, drive = Path(root), Path(drive)
    code = ('import importlib.metadata as m,json,sys;from pathlib import Path;'
            'p={d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions()};'
            'Path(sys.argv[1]).write_text(json.dumps(p,sort_keys=True))')
    versions_path = root/'native_versions.json'
    execute([py, '-B', '-c', code, versions_path], 'freeze_native_versions', 60, deadline)
    versions = json.loads(versions_path.read_text())
    requirements = root/'native_exact_versions.txt'
    requirements.write_text(''.join(k+'=='+v+'\n' for k, v in sorted(versions.items())))
    wheels = root/'native_wheels'
    wheels.mkdir()
    for path in (root/'reused_wheels').glob('*.whl'):
        shutil.copyfile(path, wheels/path.name)
    execute([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:', '--no-deps',
        '--find-links', root/'reused_wheels', '--dest', wheels, '-r', requirements],
        'save_exact_native_wheels', 300, deadline)
    distributions = {}
    assets = []
    for path in sorted(wheels.glob('*.whl')):
        with zipfile.ZipFile(path) as zipped:
            metadata = [n for n in zipped.namelist() if n.endswith('.dist-info/METADATA') and len(n.split('/')) == 2]
            if len(metadata) != 1:
                raise ValueError('Invalid native wheel metadata')
            meta = email.message_from_bytes(zipped.read(metadata[0]))
        name = meta['Name'].lower().replace('_', '-')
        if name in distributions:
            raise ValueError('Duplicate native distribution')
        digest = sha(path)
        distributions[name] = dict(version=meta['Version'], sha256=digest)
        assets.append(dict(path=path.name, bytes=path.stat().st_size, sha256=digest))
    if {k: v['version'] for k, v in distributions.items()} != versions:
        raise ValueError('Saved native wheels do not match installed environment')
    lock = wheels/'requirements.lock'
    lock.write_text(''.join(name+'=='+v['version']+' --hash=sha256:'+v['sha256']+'\n'
                           for name, v in sorted(distributions.items())))
    assets.append(dict(path=lock.name, bytes=lock.stat().st_size, sha256=sha(lock)))
    manifest = dict(status='FROZEN_NATIVE_CP313_WHEELHOUSE', python=sys.version,
        platform=platform.platform(), versions=versions, assets=assets,
        restore='CreateLinuxCP313venv; pip --no-index --require-hashes --find-links wheels -r requirements.lock; require OSMesa and source compatibility')
    exclusive(wheels/'manifest.json', manifest)
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    archive = root/'native_environment.tar'
    with tarfile.open(archive, 'x') as packed:
        for path in sorted(wheels.iterdir()):
            packed.add(path, arcname=path.name, recursive=False)
    destination = drive/'environment'/('native_cp313_'+digest[:16]+'.tar')
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        if sha(destination) != sha(archive):
            raise ValueError('Existing native environment object differs')
    else:
        shutil.copyfile(archive, destination)
    if sha(destination) != sha(archive):
        raise ValueError('Native environment Drive readback differs')
    receipt = dict(status='NATIVE_ENVIRONMENT_ARCHIVED_MOUNT_READBACK', archive=str(destination),
        bytes=destination.stat().st_size, sha256=sha(destination), manifest_sha256=sha(wheels/'manifest.json'),
        native_calls=0, deployment_restore='NOT_YET_TESTED', evidence_level='DRIVE_MOUNT_READBACK')
    commit = destination.with_name(destination.name+'.COMMITTED.json')
    if not commit.exists():
        exclusive(commit, receipt)
    exclusive(root/'NATIVE_ENVIRONMENT_ARCHIVE.json', receipt)
    return receipt
