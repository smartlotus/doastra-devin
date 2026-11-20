"""Exact batch04 recovery adapter. Transport is injected from existing Drive API."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from .intake import need, sha

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT/'reports/branch2_expert_batch04_20261023'
CACHE = ROOT/'.runtime/b2_expert_batch04_20261023'
OUTPUT = ROOT/'reports/b2_kaggle_20261026'
EXECUTION = OUTPUT/'batch04_recovery002'


def read(p):
    return json.loads(Path(p).read_bytes())


def confined(p):
    p = Path(p).resolve()
    p.relative_to(OUTPUT.resolve())
    return p


def valid(path, ref):
    return path.is_file() and path.stat().st_size == ref['bytes'] and sha(path) == ref['sha256']


def pending_batch(old=OLD):
    """The existing batch commits atomically: never reinterpret partial rows as commits."""
    scope = read(old/'SCOPE.json')
    marker = old/'processed/COMMITTED.json'
    if marker.exists():
        c = read(marker)
        need(c['handoff_sha256'] == scope['source_handoff_sha256'], 'COMMITTED_SOURCE_DRIFT')
        for name, digest in c['files'].items():
            need(Path(name).name == name and sha(marker.parent/name) == digest, 'COMMITTED_OUTPUT_DRIFT')
        return []
    need(not any((old/n).exists() for n in ('ATTEMPT.json', 'ANALYSIS_LOCK', 'processed.pending')),
         'PARTIAL_ATTEMPT_REQUIRES_ORIGINAL_OWNER_RECONCILIATION')
    return scope['allowed_roots']


def plan(old=OLD, cache=CACHE):
    scope = read(old/'SCOPE.json'); h = read(old/'SOURCE_HANDOFF.json')
    need(sha(old/'SOURCE_HANDOFF.json') == scope['source_handoff_sha256'], 'HANDOFF_BYTES')
    need([r['root'] for r in h['root_receipts']] == scope['allowed_roots'] == list(range(944095,944115)), 'EXACT_ROOTS')
    objects = [('FINAL_STATE.json', scope['final_state_provider'])]
    for r in h['root_receipts']:
        objects += [(str(r['root'])+'.tar', r['archive']), (str(r['root'])+'.commit.json', r['commit'])]
    rows = []
    for name, ref in objects:
        path = cache/name
        ok = valid(path, ref)
        rows.append(dict(name=name, ref=ref, original_path=str(path.resolve()),
                         status='VERIFIED_REUSE' if ok else ('PRESERVE_CORRUPT_RESTORE_SEPARATELY' if path.exists() else 'MISSING'),
                         observed=dict(bytes=path.stat().st_size, sha256=sha(path)) if path.is_file() else None))
    return dict(schema='B2_BATCH04_ORIGINAL_OBJECT_RECOVERY_V1', original=str(old.resolve()),
                source_files={n:sha(old/n) for n in ('SCOPE.json','SOURCE_HANDOFF.json','SOURCE_CONTRACT.json',
                    'OBSERVATION_CONTRACT.json','analyze.py','incremental.py','source_adapter.py')},
                handoff_id=h['handoff_id'], objects=rows, pending_roots=pending_batch(old),
                restore_count=sum(r['status']!='VERIFIED_REUSE' for r in rows),
                restore_bytes=sum(r['ref']['bytes'] for r in rows if r['status']!='VERIFIED_REUSE'),
                disk_admission=scope['disk_admission'], provider_calls_executed=0,
                transport_interface='existing readonly_drive.create(...).verify_bytes(file_id, sha256, bytes, output=stream)')


def bind(p):
    old = Path(p['original'])
    need(old.resolve() == OLD.resolve(), 'ORIGINAL_BATCH_ONLY')
    for name, digest in p['source_files'].items():
        need(Path(name).name == name and sha(old/name) == digest, 'ORIGINAL_SOURCE_DRIFT')
    current = plan()
    need([(r['name'],r['ref']) for r in current['objects']] == [(r['name'],r['ref']) for r in p['objects']], 'PROVIDER_OBJECT_DRIFT')
    return old


def restored_paths(p, directory):
    """Full 41-object validation, retaining all original corrupt/partial files."""
    directory = confined(directory); bind(p)
    paths = {}
    for row in p['objects']:
        original = Path(row['original_path'])
        path = original if valid(original, row['ref']) else directory/row['name']
        need(valid(path, row['ref']), 'SOURCE_NOT_RESTORED:'+row['name'])
        paths[row['name']] = path
    return paths


def restore_missing(p, directory, api):
    """Owner-only external step. No credential loading or new transport implementation.

    Caller supplies the existing read-only Drive facade and current short access.
    This function was exercised with a fake API only in this development task.
    """
    directory = confined(directory); bind(p)
    if not pending_batch():
        return dict(status='ALREADY_COMMITTED_NO_WORK', downloaded=0)
    directory.mkdir(parents=True, exist_ok=True)
    missing = [r for r in p['objects'] if not valid(Path(r['original_path']),r['ref'])
               and not valid(directory/r['name'],r['ref'])]
    reserve = sum(r['ref']['bytes'] for r in missing) + p['disk_admission']['unpack_upper_bound_bytes'] + p['disk_admission']['small_metadata_reserve_bytes']
    need(shutil.disk_usage(directory).free >= reserve, 'ORIGINAL_DISK_RESERVE')
    for row in missing:
        target = directory/row['name']
        # Failed transfers remain named .pending; no implicit retry/truncation.
        partial = directory/(row['name']+'.pending')
        need(not target.exists() and not partial.exists(), 'RECOVERY_ATTEMPT_REQUIRES_OWNER_RECONCILIATION')
        ref = row['ref']
        with partial.open('xb') as stream:
            api.verify_bytes(ref['file_id'], ref['sha256'], ref['bytes'], output=stream)
        need(valid(partial, ref), 'RESTORED_BYTES_DIFFER')
        partial.rename(target)
    restored_paths(p, directory)
    return dict(status='ALL_41_ORIGINAL_OBJECTS_VERIFIED', downloaded=len(missing))


def prepare_execution(p, restored, execution):
    """Stage original analyzer in a new output scope; do not execute science."""
    old = bind(p); execution = confined(execution)
    need(execution == EXECUTION.resolve(), 'SINGLE_CONTINUATION_OUTPUT_IDENTITY')
    roots = pending_batch(old)
    if not roots:
        return dict(status='ALREADY_COMMITTED_NO_WORK', added=0)
    paths = restored_paths(p, restored)  # Before any output creation.
    execution.mkdir(parents=True, exist_ok=False)
    cache = execution/'inputs'; cache.mkdir()
    for name, path in paths.items():
        os.link(path, cache/name)  # Immutable bytes only; no new large copies.
    for name in p['source_files']:
        shutil.copyfile(old/name, execution/name)
    rows = [dict(name=r['name'], ref=r['ref'], cache_path=str((cache/r['name']).relative_to(ROOT)),
                 mode='EXISTING_VERIFIED_BYTES') for r in p['objects']]
    (execution/'INPUT_READBACK.json').write_text(json.dumps(dict(status='ALL_EXACT_INPUT_BYTES_VERIFIED',
        objects_count=41, objects=rows)),encoding='utf-8')
    (execution/'RECOVERY_BINDING.json').write_text(json.dumps(p,indent=2),encoding='utf-8')
    return dict(status='ORIGINAL_ANALYZER_STAGED_NOT_EXECUTED', execution=str(execution), roots=roots)


def run_original(execution):
    """For the scientific owner after explicit scope assignment, never called by builder/tests."""
    execution = confined(execution); p = read(execution/'RECOVERY_BINDING.json'); bind(p)
    need(execution == EXECUTION.resolve(), 'SINGLE_CONTINUATION_OUTPUT_IDENTITY')
    if not pending_batch():
        return dict(status='ALREADY_COMMITTED_NO_WORK', added=0)
    for name, digest in p['source_files'].items():
        need(sha(execution/name)==digest, 'STAGED_SOURCE_DRIFT')
    saved = {k:sys.modules.get(k) for k in ('incremental','source_adapter')}
    try:
        for name, filename in [('incremental','incremental.py'),('source_adapter','source_adapter.py'),('b2_original_analysis','analyze.py')]:
            spec=importlib.util.spec_from_file_location(name,execution/filename)
            module=importlib.util.module_from_spec(spec)
            if name in saved:sys.modules[name]=module
            spec.loader.exec_module(module)
        module.ROOT=ROOT; module.HERE=execution; module.CACHE=execution/'inputs'
        module.main()  # Existing atomic batch commit/dedup/failure accounting.
    finally:
        for k,v in saved.items():
            if v is None:sys.modules.pop(k,None)
            else:sys.modules[k]=v


def main():
    parser=argparse.ArgumentParser(description='Read-only original batch04 recovery plan/verification')
    parser.add_argument('--verify-restored')
    args=parser.parse_args(); p=plan()
    if args.verify_restored:
        paths=restored_paths(p,args.verify_restored)
        print(json.dumps(dict(status='ALL_41_ORIGINAL_OBJECTS_VERIFIED', paths={k:str(v) for k,v in paths.items()}),indent=2))
    else: print(json.dumps(p,indent=2))


if __name__=='__main__':main()
