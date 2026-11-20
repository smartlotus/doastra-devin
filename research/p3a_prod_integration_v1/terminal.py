"""Publish last receipt under the writer lease; verify after actual release."""
import json
from pathlib import Path
from . import io


def publish(run,c,b):
    run=Path(run);b.tick(True)
    if b.s['pending'] is not None:raise ValueError('Parent pending')
    io.write(run/'RESULT.json',dict(status='COMPLETE',kind=c['kind'],contract_digest=c['digest'],real_native=0,models_trained=0))
    io.write(run/'CLEANUP.json',dict(status='CPU_CALLBACKS_CLOSED',writer_release_required=True,contract_digest=c['digest']))
    b.s['status']='COMPLETE';b.persist()
    io.write(run/'COMPLETE.json',dict(schema='prod-integration-completion-v1',contract_digest=c['digest'],files={n:io.sha(run/n) for n in ('RESULT.json','BUDGET.json','CLEANUP.json','COLLECTION_AUDIT.json')}))


def completion(run,c):
    run=Path(run)
    if (run/'owner.json').exists():raise ValueError('writer active')
    receipt=json.loads((run/'COMPLETE.json').read_text())
    required={'RESULT.json','BUDGET.json','CLEANUP.json','COLLECTION_AUDIT.json'}
    if receipt.get('schema')!='prod-integration-completion-v1' or receipt.get('contract_digest')!=c['digest'] or set(receipt.get('files',{}))!=required:raise ValueError('receipt identity/keys')
    docs={}
    for name,h in receipt['files'].items():
        if not isinstance(h,str) or len(h)!=64 or io.sha(run/name)!=h:raise ValueError('receipt hash')
        docs[name]=json.loads((run/name).read_text())
        if docs[name].get('contract_digest')!=c['digest']:raise ValueError('contract identity')
    if docs['RESULT.json'].get('status')!='COMPLETE' or docs['RESULT.json'].get('real_native')!=0:raise ValueError('result state')
    if docs['BUDGET.json'].get('status')!='COMPLETE' or docs['BUDGET.json'].get('pending') is not None:raise ValueError('budget state')
    if docs['CLEANUP.json'].get('status')!='CPU_CALLBACKS_CLOSED' or docs['COLLECTION_AUDIT.json'].get('status')!='PASS_SAVED_COLLECTION_AUDIT':raise ValueError('cleanup/audit state')
    lock=Path(__file__).resolve().parents[2]/'.runtime/campaign.lock'
    if lock.exists() and json.loads(lock.read_text()).get('run')==str(run):raise ValueError('lease not released')
    return True
