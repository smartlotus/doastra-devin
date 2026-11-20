"""Verify and relocate the unchanged B1 input packet; no model or network calls."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile

PACKET_BYTES = 58552320
PACKET_SHA = 'daf28e37de80ab9f42f89ba9f6eeca76dadba78d55202f1cb8b3322108e96e3d'
SCOPE_SHA = 'f0ef506cb9e389dbea251209cbef81af4af8cea75185ad16b0b22c2bc14284ec'
MANIFEST_SHA = 'd28b662e20fed8d071aabd03d5f5be5d6e2d1277e41c3e77d28250a4fe064291'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_manifest(manifest):
    if (manifest.get('archive') != {'bytes': PACKET_BYTES, 'sha256': PACKET_SHA}
            or manifest.get('scope_sha256') != SCOPE_SHA):
        raise ValueError('Original packet and scientific scope required')
    members = manifest['members']
    if len(members) != 46:
        raise ValueError('Original 46-member input closure required')
    for name, row in members.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name
                or path.as_posix() != name or type(row['bytes']) is not int
                or row['bytes'] < 0):
            raise ValueError('Unsafe member metadata')
    return members


def inspect(archive, manifest):
    members = validate_manifest(manifest)
    archive = Path(archive)
    if archive.stat().st_size != PACKET_BYTES or sha(archive) != PACKET_SHA:
        raise ValueError('Original full archive identity differs')
    seen = set()
    with tarfile.open(archive, 'r:') as tf:
        for item in tf:
            if item.name not in members or item.name in seen or not item.isfile():
                raise ValueError('Unexpected, duplicate or nonregular member')
            row = members[item.name]
            if item.size != row['bytes']:
                raise ValueError('Member size differs')
            with tf.extractfile(item) as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != row['sha256']:
                    raise ValueError('Member hash differs')
            seen.add(item.name)
    if seen != set(members):
        raise ValueError('Missing frozen input member')
    return members


def restore(archive, manifest, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('No overwrite of a prior restoration or execution')
    members = inspect(archive, manifest)
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, 'r:') as tf:
        seen = set()
        for item in tf:
            if (item.name not in members or item.name in seen or not item.isfile()
                    or item.size != members[item.name]['bytes']):
                raise ValueError('Archive changed after validation')
            seen.add(item.name)
            target = destination / item.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(item) as source, target.open('xb') as out:
                shutil.copyfileobj(source, out)
            if sha(target) != members[item.name]['sha256']:
                raise ValueError('Restored member differs; partial destination retained')
    if seen != set(members) or sha(archive) != PACKET_SHA:
        raise ValueError('Archive changed during restoration')
    result = {'status': 'ORIGINAL_INPUTS_RELOCATED_NOT_RUNTIME_QUALIFIED',
              'scope_sha256': SCOPE_SHA, 'archive_sha256': PACKET_SHA,
              'members': len(seen), 'model_calls': 0, 'optimizer_steps': 0}
    with (destination / 'KAGGLE_INPUTS_VERIFIED.json').open('x') as f:
        json.dump(result, f, indent=2)
    return result


def restore_unpacked(manifest_path, destination):
    """Restore Kaggle's unpacked dataset without trusting its mount hierarchy."""
    manifest_path, destination = Path(manifest_path), Path(destination)
    if sha(manifest_path) != MANIFEST_SHA:
        raise ValueError('Pinned original input manifest required')
    members = validate_manifest(json.loads(manifest_path.read_text()))
    source = (manifest_path.parent / 'OFFLINE_DIAGNOSTIC').resolve()
    destination.mkdir(parents=True, exist_ok=False)
    for name, row in members.items():
        origin = source / name
        origin.resolve().relative_to(source)
        if origin.is_symlink() or not origin.is_file():
            raise ValueError('Regular original input required')
        if origin.stat().st_size != row['bytes'] or sha(origin) != row['sha256']:
            raise ValueError('Provider input member differs')
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with origin.open('rb') as inp, target.open('xb') as out:
            shutil.copyfileobj(inp, out)
        if target.stat().st_size != row['bytes'] or sha(target) != row['sha256']:
            raise ValueError('Restored input member differs')
    receipt = dict(status='PROVIDER_UNPACKED_ORIGINAL_46_MEMBERS_RESTORED',
                   manifest_sha256=MANIFEST_SHA, members=len(members), scientific_calls=0)
    with (destination / 'KAGGLE_INPUTS_VERIFIED.json').open('x') as stream:
        json.dump(receipt, stream, indent=2)
    return receipt


def stage(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    destination.relative_to(root)
    original = root / '.runtime/b1_offline_compare_20261024/packet001'
    manifest = json.loads((original / 'PREPARED.json').read_text(encoding='utf-8'))
    archive = original / 'OFFLINE_DIAGNOSTIC.tar'
    inspect(archive, manifest)
    destination.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(archive, destination / archive.name)
    for source, name in [(original / 'PREPARED.json', 'INPUT_MANIFEST.json'),
                         (Path(__file__), 'capsule.py'),
                         (root / 'research/b1_offline_compare_20261024/receive.py', 'receive.py')]:
        shutil.copyfile(source, destination / name)
    inspect(destination / archive.name, manifest)
    files = {p.name: {'bytes': p.stat().st_size, 'sha256': sha(p)}
             for p in destination.iterdir() if p.is_file()}
    receipt = {'status': 'KAGGLE_INPUT_UPLOAD_READY_NOT_SUBMITTED', 'files': files,
               'scientific_scope_sha256': SCOPE_SHA, 'model_calls': 0,
               'contains_credentials': False,
               'remaining': ['actual GPU', 'qualified environment',
                             'single-attempt execution binding', 'provider result readback']}
    (destination / 'STAGED.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    return receipt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--destination', required=True)
    args = p.parse_args()
    print(json.dumps(restore(args.archive,
                            json.loads(Path(args.manifest).read_text(encoding='utf-8')),
                            args.destination), indent=2))
