"""Restore exact ACT history from one relay pack and recent kernel outputs."""
import hashlib
from pathlib import Path

from history_pack import unpack_pack, write_pack

SOURCES = {'scope': 'FORMAL_SCOPE.json',
           'worker_terminal': 'formal_work/WORKER_TERMINAL.json',
           'terminal_archive': 'FORMAL_TERMINAL.tar'}
PACK = 'ACT_HISTORY.tar.gz.bin'


def proof(path):
    h = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''):
            h.update(chunk)
            size += len(chunk)
    return dict(bytes=size, sha256=h.hexdigest())


def copy_verified(source, dest, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    with source.open('rb') as raw, dest.open('xb') as saved:
        for chunk in iter(lambda: raw.read(4 << 20), b''):
            size += len(chunk)
            assert size <= expected['bytes'], source
            h.update(chunk)
            saved.write(chunk)
    assert size == expected['bytes'] and h.hexdigest() == expected['sha256'], source


def without_path(ref):
    return {k: ref[k] for k in ('bytes', 'sha256')}


def assemble(target, mounts, legacy_paths, nodes, anchor, relay_out):
    target, mounts = Path(target), Path(mounts)
    for name in legacy_paths:
        # These names and source bytes were verified by the unchanged 029 assembler.
        source = target / name
        dest = target / 'legacy025' / name
        copy_verified(source, dest, proof(source))
    prefix = anchor['nodes'] if anchor else 0
    if anchor:
        hits = [p for p in mounts.rglob(PACK)
                if p.is_file() and p.stat().st_size == anchor['proof']['bytes']
                and proof(p) == anchor['proof']]
        assert len(hits) == 1, 'Exact source-bound ACT relay pack absent or ambiguous'
        unpack_pack(hits[0], target, nodes[:prefix])

    scopes = {node['scope']['sha256']: node for node in nodes[prefix:]}
    assert len(scopes) == len(nodes) - prefix
    found = {}
    for p in mounts.rglob('FORMAL_SCOPE.json'):
        if not p.is_file():
            continue
        actual = proof(p)
        node = scopes.get(actual['sha256'])
        if node is not None and actual == without_path(node['scope']):
            assert actual['sha256'] not in found, 'Ambiguous exact ACT scope mount'
            found[actual['sha256']] = p.parent
    assert found.keys() == scopes.keys(), 'Exact recent ACT scope mount absent'
    for node in nodes[prefix:]:
        source = found[node['scope']['sha256']]
        for key, name in SOURCES.items():
            ref = node[key]
            copy_verified(source / name, target / ref['path'], without_path(ref))
        assert proof(target / node['acceptance']['path']) == without_path(node['acceptance'])

    if relay_out is not None:
        relay_out = Path(relay_out)
        relay_out.parent.mkdir(parents=True, exist_ok=True)
        write_pack(target, nodes, relay_out)
