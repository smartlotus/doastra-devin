"""Required artifacts complete under lease; strict receipt accepted after release."""
from pathlib import Path
import json
from . import evidence as io

REQUIRED={'RESULT.json','BUDGET.json','CLEANUP.json','AUDIT.json'}


def publish(run,c,b,audit):
    if b.s['pending'] is not None:raise ValueError('parent pending')
    b.tick(True)
    io.write(run/'AUDIT.json',audit)
    io.write(run/'RESULT.json',dict(status='COMPLETE',kind=c['kind'],contract_digest=c['digest'],scientific=False))
    io.write(run/'CLEANUP.json',dict(status='WORLD_CLOSED_RELEASE_PENDING',contract_digest=c['digest']))
    b.s['status']='COMPLETE';b.persist()
    io.write(run/'COMPLETE.json',dict(schema='minimal-json-completion-v1',contract_digest=c['digest'],files={p:io.sha(run/p) for p in REQUIRED}))


def complete(run,c):
    run=Path(run)
    if (run/'owner.json').exists():raise ValueError('writer still present')
    receipt=json.loads((run/'COMPLETE.json').read_text(encoding='utf-8-sig'))
    if receipt.get('schema')!='minimal-json-completion-v1' or receipt.get('contract_digest')!=c['digest'] or set(receipt.get('files',{}))!=REQUIRED:raise ValueError('receipt identity/keys')
    data={}
    for name,h in receipt['files'].items():
        if not isinstance(h,str) or len(h)!=64 or io.sha(run/name)!=h:raise ValueError('receipt hash')
        data[name]=json.loads((run/name).read_text(encoding='utf-8-sig'))
        if data[name].get('contract_digest')!=c['digest']:raise ValueError('document contract')
    if data['RESULT.json'].get('status')!='COMPLETE' or data['RESULT.json'].get('scientific') is not False:raise ValueError('result state')
    if data['BUDGET.json'].get('status')!='COMPLETE' or data['BUDGET.json'].get('pending') is not None:raise ValueError('budget state')
    expected_audit='PASS_TINY_NATIVE_INTEGRATION' if c['kind']=='TINY_NATIVE_MINIMAL_JSON' else 'PASS_SAVED_COLLECTION_AUDIT'
    if data['CLEANUP.json'].get('status')!='WORLD_CLOSED_RELEASE_PENDING' or data['AUDIT.json'].get('status')!=expected_audit:raise ValueError('cleanup/audit state')
    lock=Path(__file__).resolve().parents[2]/'.runtime/campaign.lock'
    if lock.exists() and json.loads(lock.read_text(encoding='utf-8-sig')).get('run')==str(run):raise ValueError('lease active')
    return data
