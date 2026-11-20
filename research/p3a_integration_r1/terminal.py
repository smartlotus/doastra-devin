"""Receipt-last completion, after actual worker exit and resource release."""
import json
from pathlib import Path
from . import io

ROOT = Path(__file__).resolve().parents[2]
FILES = {'RESULT.json', 'BUDGET.json', 'FINAL_CLEANUP.json', 'SUPERVISION.json'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def require_released(run):
    run = Path(run).resolve()
    if (run/'owner.json').exists() or (run/'supervisor.lock').exists() or (run/'collection/native_transactions/WRITER.json').exists():
        raise ValueError('Worker/native writer has not released ownership')
    lock = ROOT/'.runtime/campaign.lock'
    if lock.exists() and read(lock).get('run') == str(run):
        raise ValueError('Actual resource lease still held')


def prepare(b, result):
    b.tick(True)  # All fallible budget checks happen before completion.
    if b.s['pending'] is not None:
        raise ValueError('Unresolved parent work cannot finalize')
    b.s['status'] = 'FINALIZING'
    b.persist()
    io.write(b.run/'RESULT.json', dict(result, status='ARTIFACTS_DURABLE_PENDING_EXIT',
             contract_digest=b.c['digest'], independent_confirmation=False, long_term_goal_achieved=False))


def publish(store, c, supervision):
    """The supervisor calls this only after wait() returned for its named child."""
    run = store.run
    require_released(run)
    if supervision.get('exit_code') != 0 or supervision.get('expired') is not False or supervision.get('worker_exited') is not True:
        raise ValueError('A real clean child exit is required')
    if supervision.get('contract_digest') != c['digest'] or supervision.get('run') != str(run):
        raise ValueError('Supervisor identity mismatch')
    budget, result = read(run/'BUDGET.json'), read(run/'RESULT.json')
    if budget.get('status') != 'FINALIZING' or budget.get('pending') is not None or budget.get('contract_digest') != c['digest']:
        raise ValueError('Not a clean finalizing budget')
    if result.get('status') != 'ARTIFACTS_DURABLE_PENDING_EXIT' or result.get('contract_digest') != c['digest']:
        raise ValueError('No durable work result')
    validate_artifacts(run, result)
    store.write(run/'SUPERVISION.json', supervision)
    store.write(run/'FINAL_CLEANUP.json', dict(status='SUCCESS', owner_removed=True,
                lease_released=True, contract_digest=c['digest']))
    budget['status'] = 'COMPLETE'
    store.write(run/'BUDGET.json', budget, replace=True)
    store.reconcile()
    store.write(run/'COMPLETE_RECEIPT.json', dict(schema='p3a-completion-r1', contract_digest=c['digest'],
                files={name: io.sha(run/name) for name in sorted(FILES)}))
    # No further required writes or ticks follow the receipt.


def completion(run, c):
    run = Path(run).resolve()
    require_released(run)
    receipt = read(run/'COMPLETE_RECEIPT.json')
    if type(receipt) is not dict or set(receipt) != {'schema','contract_digest','files'} or receipt['schema'] != 'p3a-completion-r1' or receipt['contract_digest'] != c['digest']:
        raise ValueError('Completion receipt identity/schema differs')
    files = receipt['files']
    if type(files) is not dict or set(files) != FILES:
        raise ValueError('Missing or extra completion files')
    docs = {}
    for name, digest in files.items():
        if type(digest) is not str or len(digest) != 64 or any(x not in '0123456789abcdef' for x in digest) or io.sha(run/name) != digest:
            raise ValueError('Completion hash mismatch')
        doc = read(run/name)
        if type(doc) is not dict or doc.get('contract_digest') != c['digest']:
            raise ValueError('Completion document identity/type')
        docs[name] = doc
    b, r, cleanup, s = [docs[n] for n in ('BUDGET.json','RESULT.json','FINAL_CLEANUP.json','SUPERVISION.json')]
    if b.get('status') != 'COMPLETE' or 'pending' not in b or b['pending'] is not None or r.get('status') != 'ARTIFACTS_DURABLE_PENDING_EXIT':
        raise ValueError('Completion state differs')
    if cleanup.get('status') != 'SUCCESS' or cleanup.get('lease_released') is not True or cleanup.get('owner_removed') is not True:
        raise ValueError('Cleanup incomplete')
    if s.get('exit_code') != 0 or s.get('worker_exited') is not True or s.get('expired') is not False or s.get('run') != str(run) or s.get('session') != b.get('sessions'):
        raise ValueError('Supervisor exit/session differs')
    validate_artifacts(run, r)
    return True


def validate_artifacts(run, result):
    artifacts = result.get('artifacts_sha256')
    if type(artifacts) is not dict or not artifacts or 'COLLECTION_AUDIT.json' not in artifacts:
        raise ValueError('Missing work artifact manifest')
    for name, digest in artifacts.items():
        if type(name) is not str or Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Artifact escapes owned run')
        path = (run/name).resolve()
        path.relative_to(run)
        if type(digest) is not str or io.sha(path) != digest:
            raise ValueError('Work artifact hash differs')
