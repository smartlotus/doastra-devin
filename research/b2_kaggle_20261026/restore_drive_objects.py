"""Root-only bounded GET recovery using the existing Linux Drive runtime."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/b2_kaggle_20261026'
PLAN = OUT / 'BATCH04_RECOVERY_PLAN_002.json'
EXPECTED_PLAN = '704fef465506f7beddca5135bffb996057b107e8f93565c5b9069a302226483d'
DEST = OUT / 'drive_restore003'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def valid(path, ref):
    return path.is_file() and path.stat().st_size == ref['bytes'] and sha(path) == ref['sha256']


def save(name, value):
    with (DEST / name).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2)


def main():
    if os.name != 'posix' or sha(PLAN) != EXPECTED_PLAN:
        raise ValueError('Use existing Linux runtime and exact reviewed recovery plan')
    p = json.loads(PLAN.read_bytes())
    old = ROOT / 'reports/branch2_expert_batch04_20261023'
    for name, digest in p['source_files'].items():
        if Path(name).name != name or sha(old / name) != digest:
            raise ValueError('Original analysis source changed')
    if (old / 'processed/COMMITTED.json').exists() or any((old / n).exists() for n in
            ('ATTEMPT.json', 'ANALYSIS_LOCK', 'processed.pending')):
        raise ValueError('Original analysis owner reconciliation required')
    cache = ROOT / '.runtime/b2_expert_batch04_20261023'
    rows = p['objects']
    if len(rows) != 41 or len({r['name'] for r in rows}) != 41:
        raise ValueError('Exact unique object count required')
    for row in rows:
        if not re.fullmatch(r'FINAL_STATE[.]json|944(?:09[5-9]|10[0-9]|11[0-4])[.](?:tar|commit[.]json)', row['name']):
            raise ValueError('Unexpected object path')
    missing = [r for r in rows if not valid(cache / r['name'], r['ref'])
               and not valid(DEST / r['name'], r['ref'])]
    reserve = sum(r['ref']['bytes'] for r in missing) + p['disk_admission']['unpack_upper_bound_bytes'] + p['disk_admission']['small_metadata_reserve_bytes']
    if shutil.disk_usage(ROOT).free < reserve:
        raise ValueError('Insufficient original download/unpack reserve')
    empty_continuation = sys.argv[1:] == ['--resume-empty-read']
    continuation = sys.argv[1:] == ['--resume-read'] or empty_continuation
    if sys.argv[1:] and not continuation:
        raise ValueError('Only explicit original read continuation supported')
    if continuation:
        original = json.loads((DEST / 'INTENT.json').read_bytes())
        if original['plan_sha256'] != EXPECTED_PLAN or (DEST / 'RESULT.json').exists():
            raise ValueError('Original incomplete operation required')
        seconds = int(300 - (time.time() - (DEST / 'INTENT.json').stat().st_mtime))
        if seconds <= 0:
            raise ValueError('Original bounded operation window expired')
        save('CONTINUE_EMPTY_READ_002.json' if empty_continuation else 'CONTINUE_READ_001.json', dict(reason='Fresh metadata GET succeeded; retain failed bytes and use one explicit read continuation',
            remaining_seconds=seconds, new_provider_writes=0))
    else:
        DEST.mkdir(exist_ok=False)
        save('INTENT.json', dict(plan_sha256=EXPECTED_PLAN, objects=len(missing),
            bytes=sum(r['ref']['bytes'] for r in missing), max_seconds=300,
            provider_operations='GET exact original object metadata/media only',
            no_new_scientific_calls=True, automatic_replay=False))
        seconds = 300
    def timeout(*args):
        raise TimeoutError('Recovery deadline; preserve partial bytes')
    signal.signal(signal.SIGALRM, timeout); signal.alarm(seconds)
    completed = []
    try:
        from research.pusht_formal_act_20261024.runtime_assets.drive_transport import DriveAPI, LocalAuth
        api = DriveAPI(LocalAuth())
        for row in missing:
            ref = row['ref']; metadata = api.metadata(ref['file_id'])
            if metadata.get('trashed') or ref['parent_id'] not in metadata.get('parents', []) or int(metadata['size']) != ref['bytes']:
                raise ValueError('Original object parent/size differs')
            target = DEST / row['name']; partial = target.with_name(target.name + '.pending')
            if empty_continuation and partial.exists():
                if partial.stat().st_size != 0:
                    raise ValueError('Nonempty partial requires exact byte-range reconciliation')
                # Preserve the empty first attempt, never truncate or remove it.
                partial = target.with_name(target.name + '.read2.pending')
            with partial.open('xb') as stream:
                count = api.verify_bytes(ref['file_id'], ref['sha256'], ref['bytes'], output=stream)
            if count != ref['bytes'] or not valid(partial, ref):
                raise ValueError('Full original object bytes differ')
            partial.rename(target)
            completed.append(dict(name=row['name'], ref=ref))
            print(json.dumps(dict(verified=len(completed), total=len(missing), name=row['name'])), flush=True)
        for row in rows:
            if not (valid(cache / row['name'], row['ref']) or valid(DEST / row['name'], row['ref'])):
                raise ValueError('Full object set unavailable')
        save('RESULT.json', dict(status='ALL_41_ORIGINAL_OBJECTS_VERIFIED', downloaded=completed,
            reused=len(rows)-len(missing), scientific_analysis_executed=False))
    except BaseException as error:
        error_name = 'CONTINUE_EMPTY_ERROR_002.json' if empty_continuation else ('CONTINUE_ERROR_001.json' if continuation else 'ERROR.json')
        save(error_name, dict(error_type=type(error).__name__, completed=completed,
            partial_retained=True, automatic_replay=False))
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        print(json.dumps(dict(status='RECOVERY_INCOMPLETE', error_type=type(error).__name__)))
        raise SystemExit(1)
