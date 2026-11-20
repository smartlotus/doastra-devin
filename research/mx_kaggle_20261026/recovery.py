"""Offline original MX capsule. No credentials, cloud calls or admission tickets."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

PLAN_SHA = '4a7df23fb3e4cfcbd591a5e5fde445173984ff64fb501161c79c53a9fe82f719'
CONTRACT_SHA = 'f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def name(value):
    p = PurePosixPath(value)
    if not value or p.is_absolute() or '..' in p.parts or ':' in value or '\\' in value or p.as_posix() != value:
        raise ValueError('Unsafe capsule member')
    return value


def manifest(raw):
    if sha(raw) != PLAN_SHA:
        raise ValueError('Original mounted007 plan required')
    value = json.loads(raw)
    if value['contract_sha256'] != CONTRACT_SHA:
        raise ValueError('Original MX contract required')
    return {name(k): v for k, v in value['files'].items()}


def verify_file(raw, ref):
    if len(raw) != ref['bytes'] or sha(raw) != ref['sha256']:
        raise ValueError('Frozen member bytes differ')


def build(packet, output):
    packet, output = Path(packet).resolve(), Path(output)
    raw = (packet / 'MX_ENVIRONMENT.json').read_bytes()
    files = manifest(raw)
    # Only the hash-pinned manifest is eligible. Never recursively include private files.
    payload = {'MX_ENVIRONMENT.json': raw}
    for relative, ref in files.items():
        source = packet / relative
        source.resolve().relative_to(packet)
        if source.is_symlink():
            raise ValueError('Symlink source refused')
        content = source.read_bytes(); verify_file(content, ref)
        payload[relative] = content
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as target, tarfile.open(fileobj=target, mode='w') as archive:
        for relative, content in sorted(payload.items()):
            info = tarfile.TarInfo(relative); info.size = len(content); info.mode = 0o644
            archive.addfile(info, io.BytesIO(content))
    return inspect(output)


def inspect(archive):
    payload = {}
    with tarfile.open(archive, 'r:') as source:
        for item in source:
            key = name(item.name)
            if key in payload or not item.isfile() or item.size > 32 * 1024 * 1024:
                raise ValueError('Unexpected capsule member type, duplicate or size')
            payload[key] = source.extractfile(item).read()
    files = manifest(payload['MX_ENVIRONMENT.json'])
    if set(payload) != set(files) | {'MX_ENVIRONMENT.json'}:
        raise ValueError('Unexpected or missing member; no credentials permitted')
    for key, ref in files.items():
        verify_file(payload[key], ref)
    contract = json.loads(payload['MX_CONTRACT.json'])
    if (contract['total_updates'], contract['expected_episodes']) != (500, 24):
        raise ValueError('Original science budget differs')
    return dict(status='LOCAL_CAPSULE_VERIFIED_NOT_CLOUD_ADMITTED',
                plan_sha256=PLAN_SHA, contract_sha256=CONTRACT_SHA,
                members=len(payload), bytes=Path(archive).stat().st_size,
                sha256=sha(Path(archive).read_bytes()), formal_updates=500,
                formal_episodes=24, provider_verified=False)


def restore(archive, destination, expected_archive_sha):
    if sha(Path(archive).read_bytes()) != expected_archive_sha:
        raise ValueError('Caller-frozen archive SHA required')
    result = inspect(archive)
    with tarfile.open(archive, 'r:') as source:
        files = manifest(source.extractfile('MX_ENVIRONMENT.json').read())
    expected = set(files) | {'MX_ENVIRONMENT.json'}
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    seen = set()
    with tarfile.open(archive, 'r:') as source:
        for item in source:
            key = name(item.name)
            if key not in expected or key in seen or not item.isfile() or item.size > 32 * 1024 * 1024:
                raise ValueError('Archive changed during restoration')
            seen.add(key)
            raw = source.extractfile(item).read()
            if key == 'MX_ENVIRONMENT.json': manifest(raw)
            else: verify_file(raw, files[key])
            target = destination / key
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as out:
                out.write(raw)
    if seen != expected:
        raise ValueError('Missing restored member')
    # Revalidate restored bytes, including a race while reading the archive.
    files = manifest((destination / 'MX_ENVIRONMENT.json').read_bytes())
    for key, ref in files.items():
        verify_file((destination / key).read_bytes(), ref)
    if sha(Path(archive).read_bytes()) != expected_archive_sha:
        raise ValueError('Archive changed; partial restoration retained')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest='action', required=True)
    b = s.add_parser('build'); b.add_argument('--packet', required=True); b.add_argument('--output', required=True)
    i = s.add_parser('inspect'); i.add_argument('--archive', required=True)
    r = s.add_parser('restore'); r.add_argument('--archive', required=True); r.add_argument('--destination', required=True); r.add_argument('--sha256', required=True)
    a = p.parse_args()
    value = build(a.packet, a.output) if a.action == 'build' else inspect(a.archive) if a.action == 'inspect' else restore(a.archive, a.destination, a.sha256)
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
