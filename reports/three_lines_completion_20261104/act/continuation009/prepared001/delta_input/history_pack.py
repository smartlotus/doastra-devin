"""Lossless gzip transport for an explicitly bound ACT history inventory."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile


MAGIC = b'ACT_NATIVE_HISTORY_PACK_V1\n'
NODE_FILES = {
    'acceptance': 'acceptance.json',
    'scope': 'scope.json',
    'worker_terminal': 'worker.json',
    'terminal_archive': 'terminal.tar.bin',
}
CHUNK = 1024 * 1024


def revision_name(value):
    if type(value) is int:
        value = f'{value:03d}'
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{3}', value):
        raise ValueError('Canonical ACT history revision required')
    return value


def check_ref(ref, name):
    if (not isinstance(ref, dict) or set(ref) != {'path', 'bytes', 'sha256'} or ref['path'] != name
            or type(ref['bytes']) is not int or ref['bytes'] <= 0
            or not isinstance(ref['sha256'], str)
            or not re.fullmatch(r'[0-9a-f]{64}', ref['sha256'])):
        raise ValueError('Malformed ACT history reference: ' + name)
    return ref


def inventory(nodes):
    result = []
    previous = 28
    for node in nodes:
        revision = revision_name(node['revision'])
        if int(revision) <= previous:
            raise ValueError('ACT history revisions must be unique and ordered')
        previous = int(revision)
        for key, filename in NODE_FILES.items():
            result.append(check_ref(node[key], f'history/{revision}/{filename}'))
    return result


def inside(base, name):
    base = Path(base).resolve()
    path = base / name
    path.resolve().relative_to(base)
    if path.is_symlink():
        raise ValueError('ACT history member cannot be a symlink: ' + name)
    return path


def transfer(src, dst, ref):
    hasher = hashlib.sha256()
    remaining = ref['bytes']
    while remaining:
        chunk = src.read(min(CHUNK, remaining))
        if not chunk:
            raise ValueError('Truncated ACT history member: ' + ref['path'])
        dst.write(chunk)
        hasher.update(chunk)
        remaining -= len(chunk)
    if hasher.hexdigest() != ref['sha256']:
        raise ValueError('ACT history member digest differs: ' + ref['path'])


def header(refs):
    return MAGIC + json.dumps(refs, sort_keys=True, separators=(',', ':')).encode('ascii') + b'\n'


def write_pack(base, nodes, output):
    """Write a new deterministic pack after validating each exact source member."""
    refs = inventory(nodes)
    output = Path(output)
    with output.open('xb') as raw:
        try:
            with gzip.GzipFile(filename='', mode='wb', compresslevel=3, mtime=0, fileobj=raw) as pack:
                pack.write(header(refs))
                for ref in refs:
                    with inside(base, ref['path']).open('rb') as source:
                        transfer(source, pack, ref)
                        if source.read(1):
                            raise ValueError('Oversize ACT history source: ' + ref['path'])
        except BaseException:
            raw.close()
            output.unlink()
            raise
    return output


def unpack_pack(archive, base, nodes):
    """Reconstruct only the exact bound inventory and never overwrite a member."""
    refs = inventory(nodes)
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    destinations = [inside(base, ref['path']) for ref in refs]
    if any(path.exists() for path in destinations):
        raise FileExistsError('ACT history pack destination already contains a member')
    with tempfile.TemporaryDirectory(prefix='act-pack-', dir=base) as temporary:
        staging = Path(temporary)
        expected = header(refs)
        with gzip.open(archive, 'rb') as pack:
            if pack.read(len(expected)) != expected:
                raise ValueError('ACT history pack inventory differs')
            for index, ref in enumerate(refs):
                with (staging / str(index)).open('xb') as member:
                    transfer(pack, member, ref)
            if pack.read(1):
                raise ValueError('Unexpected bytes after final ACT history member')
        installed = []
        try:
            for index, destination in enumerate(destinations):
                destination.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive linking also rejects an unexpected concurrent writer.
                os.link(staging / str(index), destination)
                installed.append(destination)
        except BaseException:
            for destination in installed:
                destination.unlink()
            raise
    return base
