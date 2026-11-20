"""Evaluation-only source sealing and final commit receipts; no scientific replay."""
from pathlib import Path
import hashlib
import os
import uuid

from . import recovery_runtime as rt


def bytes_sha(data):return hashlib.sha256(data).hexdigest()


def atomic_bytes(path,data):
    path=Path(path);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with temp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def recover_seal(dispatcher,protocol_path):
    """Only known before/after bytes may be restored; never overwrite alien edits."""
    folder=protocol_path.parent;tx=rt.read(folder/'EVALUATION_SEAL_TRANSACTION.json')
    current=rt.sha(dispatcher)
    if protocol_path.exists():
        if rt.sha(protocol_path)!=tx['protocol_sha256'] or current!=tx['after_sha256']:
            raise ValueError('Partial seal identity differs; preserve evidence')
        rt.atomic(folder/'EVALUATION_SEAL_COMMITTED.json',dict(status='COMMITTED',transaction_sha256=rt.sha(folder/'EVALUATION_SEAL_TRANSACTION.json')))
        return 'COMMITTED'
    before=(folder/'DISPATCHER_BEFORE_EVALUATION.ps1').read_bytes()
    if bytes_sha(before)!=tx['before_sha256'] or current not in (tx['before_sha256'],tx['after_sha256']):
        raise ValueError('Cannot roll back unrecognized dispatcher bytes')
    if current==tx['after_sha256']:atomic_bytes(dispatcher,before)
    rt.atomic(folder/'EVALUATION_SEAL_ROLLBACK.json',dict(status='ROLLED_BACK_NO_EVALUATION',
        transaction_sha256=rt.sha(folder/'EVALUATION_SEAL_TRANSACTION.json'),dispatcher_sha256=rt.sha(dispatcher)))
    return 'ROLLED_BACK'


def install_seal(dispatcher,protocol_path,before,after,manifest):
    folder=protocol_path.parent;transaction=folder/'EVALUATION_SEAL_TRANSACTION.json'
    if protocol_path.exists() or transaction.exists():raise FileExistsError('Prior seal attempt requires explicit recovery; no overwrite')
    if dispatcher.read_bytes()!=before:raise ValueError('Dispatcher changed while assembling complete manifest')
    encoded=(__import__('json').dumps(manifest,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    atomic_bytes(folder/'DISPATCHER_BEFORE_EVALUATION.ps1',before)
    rt.atomic(transaction,dict(status='PREPARED',before_sha256=bytes_sha(before),after_sha256=bytes_sha(after),
        protocol_sha256=bytes_sha(encoded),protocol_digest=manifest['digest']))
    try:
        if dispatcher.read_bytes()!=before:raise ValueError('Dispatcher changed before seal commit')
        atomic_bytes(dispatcher,after)
        atomic_bytes(protocol_path,encoded)
        recover_seal(dispatcher,protocol_path)
    except BaseException:
        recover_seal(dispatcher,protocol_path)
        raise


def completion(run):
    """Consumer acceptance requires the last-written receipt and closed owner."""
    run=Path(run);receipt=rt.read(run/'EVALUATION_COMPLETE.json')
    for name,field in [('RESULT.json','result_sha256'),('BUDGET.json','budget_sha256'),('EVALUATION_CLEANUP.json','cleanup_sha256')]:
        if rt.sha(run/name)!=receipt[field]:raise ValueError('Final completion identity differs: '+name)
    result=rt.read(run/'RESULT.json');budget=rt.read(run/'BUDGET.json');cleanup=rt.read(run/'EVALUATION_CLEANUP.json')
    if result['status']!='COMPLETE' or budget['status']!='COMPLETE' or budget['pending'] or budget['session_open']:
        raise ValueError('Final completion state is not clean')
    if cleanup['status']!='SUCCESS' or (run/'owner.json').exists():raise ValueError('Resources/owner not cleanly closed')
    for item in (result,budget,cleanup,receipt):
        if item['contract_digest']!=result['contract_digest']:raise ValueError('Completion contract differs')
    if receipt['evaluation_protocol_digest']!=result['evaluation_protocol_digest']:raise ValueError('Completion protocol differs')
    return receipt


def commit_completion(run,result,budget,cleanup):
    rt.atomic(run/'EVALUATION_CLEANUP.json',cleanup)
    rt.atomic(run/'RESULT.json',result)
    budget.s.update(status='COMPLETE',session_open=None);budget.tick(True)
    # The owner file is removed before the last-written receipt, by the caller.
    if (run/'owner.json').exists():raise RuntimeError('Owner must close before completion commit')
    rt.atomic(run/'EVALUATION_COMPLETE.json',dict(status='COMPLETE',contract_digest=result['contract_digest'],
        evaluation_protocol_digest=result['evaluation_protocol_digest'],result_sha256=rt.sha(run/'RESULT.json'),
        budget_sha256=rt.sha(run/'BUDGET.json'),cleanup_sha256=rt.sha(run/'EVALUATION_CLEANUP.json')))
    return completion(run)
