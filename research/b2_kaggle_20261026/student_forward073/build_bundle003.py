"""Build bundle revision003/final001 for the B2 analysis003 experiment.

The 085 executor stages a source tree from SOURCE_OVERLAY.tar inside a bundle, so the plan,
the scope and the worker/receive pair travel inside that archive and are bound by four
metadata files. This revision replaces exactly those four members and regenerates every
hash that moves, asserting that the other nineteen members stay byte-identical.

Conventions copied from revision002 rather than invented: sorted member names, PAX format,
mode 0666, one member per file.
"""
import hashlib
import io
import json
import pathlib
import tarfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[3]
OLD = ROOT / 'reports/b2_kaggle_20261026/student_forward073/revision002/final001'
NEW = ROOT / 'reports/b2_kaggle_20261026/student_forward073/revision003/final001'

REPLACEMENTS = {
    'reports/b2_kaggle_20261026/student_fit063/analysis002/REQUESTS.json':
        ('reports/b2_kaggle_20261026/student_fit063/analysis003/REQUESTS.json', True),
    'reports/b2_kaggle_20261026/student_forward066/SCOPE_PREPARED_004.json':
        ('reports/b2_kaggle_20261026/student_forward090/SCOPE_PREPARED_005.json', False),
    'research/b2_kaggle_20261026/student_forward066/worker.py':
        ('research/b2_kaggle_20261026/student_forward090/worker.py', False),
    'research/b2_kaggle_20261026/student_forward066/receive.py':
        ('research/b2_kaggle_20261026/student_forward090/receive.py', False),
}
BUDGET = dict(max_queries=300, max_chunks=300, wall_seconds=900, retries=0, training=0,
              teacher=0, native=0, old_budget_changed=False)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def sha_file(path):
    return sha_bytes((ROOT / path).read_bytes())


def canonical_sha(path):
    value = json.loads((ROOT / path).read_bytes())
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                allow_nan=False).encode())


def main():
    if NEW.exists():
        raise SystemExit('revision003 already exists; refusing to overwrite')
    NEW.mkdir(parents=True)

    with tarfile.open(OLD / 'SOURCE_OVERLAY.tar') as archive:
        old_members = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    if len(old_members) != 23:
        raise SystemExit('expected 23 overlay members, found %d' % len(old_members))
    missing = set(REPLACEMENTS) - set(old_members)
    if missing:
        raise SystemExit('overlay does not hold the members to replace: %s' % sorted(missing))

    members = {}
    for name, raw in old_members.items():
        if name in REPLACEMENTS:
            new_name = REPLACEMENTS[name][0]
            members[new_name] = (ROOT / new_name).read_bytes()
        else:
            members[name] = raw
    if len(members) != 23:
        raise SystemExit('member count changed to %d' % len(members))

    stamp = time.time()
    with tarfile.open(NEW / 'SOURCE_OVERLAY.tar', 'x', format=tarfile.PAX_FORMAT) as archive:
        for name in sorted(members):
            info = tarfile.TarInfo(name)
            info.size = len(members[name])
            info.mode = 0o666
            info.mtime = stamp
            archive.addfile(info, io.BytesIO(members[name]))
    with tarfile.open(NEW / 'SOURCE_OVERLAY.tar') as archive:
        readback = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    if readback != members:
        raise SystemExit('tar readback differs from the member map')
    archive_bytes = (NEW / 'SOURCE_OVERLAY.tar').stat().st_size
    archive_sha = sha_file(str((NEW / 'SOURCE_OVERLAY.tar').relative_to(ROOT)))

    scope_path = REPLACEMENTS['reports/b2_kaggle_20261026/student_forward066/SCOPE_PREPARED_004.json'][0]
    plan_path = REPLACEMENTS['reports/b2_kaggle_20261026/student_fit063/analysis002/REQUESTS.json'][0]

    overlay = json.loads((OLD / 'OVERLAY.json').read_bytes())
    overlay['scope_path'] = scope_path
    overlay['scope_sha256'] = sha_file(scope_path)
    overlay['plan_sha256'] = canonical_sha(plan_path)
    overlay['budget'] = dict(BUDGET)
    small = {}
    for name, entry in overlay['small_sources'].items():
        if name in REPLACEMENTS:
            new_name = REPLACEMENTS[name][0]
            raw = (ROOT / new_name).read_bytes()
            small[new_name] = {'bytes': len(raw), 'sha256': sha_bytes(raw)}
        else:
            raw = (ROOT / name).read_bytes()
            if len(raw) != entry['bytes'] or sha_bytes(raw) != entry['sha256']:
                raise SystemExit('untouched small source drifted: ' + name)
            small[name] = entry
    overlay['small_sources'] = small
    overlay['source_archive'] = {'file': 'SOURCE_OVERLAY.tar', 'bytes': archive_bytes,
                                 'sha256': archive_sha}
    (NEW / 'OVERLAY.json').write_text(json.dumps(overlay, indent=1, sort_keys=True) + '\n',
                                      encoding='utf-8')

    materialization = json.loads((OLD / 'MATERIALIZATION.json').read_bytes())
    materialization['scope_sha256'] = overlay['scope_sha256']
    materialization['source_overlay_bytes'] = archive_bytes
    sources = {}
    for name, recorded in materialization['sources'].items():
        if name in REPLACEMENTS:
            new_name = REPLACEMENTS[name][0]
            sources[new_name] = sha_file(new_name)
        else:
            current = sha_file(name)
            if current != recorded:
                raise SystemExit('untouched materialization source drifted: ' + name)
            sources[name] = current
    materialization['sources'] = sources
    materialization['overlay_manifest_sha256'] = sha_file(
        str((NEW / 'OVERLAY.json').relative_to(ROOT)))
    (NEW / 'MATERIALIZATION.json').write_text(
        json.dumps(materialization, indent=1, sort_keys=True) + '\n', encoding='utf-8')

    dependency = json.loads((OLD / 'DEPENDENCY_MAP.json').read_bytes())
    dependency['scope_sha256'] = overlay['scope_sha256']
    (NEW / 'DEPENDENCY_MAP.json').write_text(
        json.dumps(dependency, indent=1, sort_keys=True) + '\n', encoding='utf-8')

    runtime = (OLD / 'RUNTIME_SPEC.json').read_bytes()
    (NEW / 'RUNTIME_SPEC.json').write_bytes(runtime)

    replaced = sorted(REPLACEMENTS.values())
    print(json.dumps({
        'members': len(members),
        'replaced': [new for new, _ in replaced],
        'source_overlay_bytes': archive_bytes,
        'source_overlay_sha256': archive_sha,
        'scope_sha256': overlay['scope_sha256'],
        'plan_sha256_canonical': overlay['plan_sha256'],
        'overlay_manifest_sha256': materialization['overlay_manifest_sha256'],
        'runtime_spec_unchanged': sha_bytes(runtime) == sha_file(
            str((OLD / 'RUNTIME_SPEC.json').relative_to(ROOT))),
        'written': str(NEW.relative_to(ROOT)),
    }, indent=1, sort_keys=True))


if __name__ == '__main__':
    main()
