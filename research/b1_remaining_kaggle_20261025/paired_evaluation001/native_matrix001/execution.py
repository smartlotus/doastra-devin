"""Sequential execution adapter for the existing root-owned lifecycle.

Hooks perform actual preparation, provider reservation, supervised child launch,
full artifact persistence and readback. No synthetic receipt or provider fallback.
The caller must hold its existing run lock. Each admitted case is attempted once.
"""
from pathlib import Path
import json
import os
import sys
from .contract import validate_matrix, sha, read

MODULE='research.b1_remaining_kaggle_20261025.paired_evaluation001.native_matrix001.worker'


def immutable(path, value):
    """Exclusive, fsynced record; a partial write prevents replay."""
    with Path(path).open('x',encoding='utf8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.flush();os.fsync(stream.fileno())


def classify(base, exit_code):
    """Only an audited, committed native trace has a scientific outcome."""
    out=Path(base)/'native'
    if not (out/'WORKER_RESULT.json').exists():
        return dict(status='TECHNICAL_UNKNOWN',full_success=None,reason='MISSING_WORKER_TERMINAL')
    result=read(out/'WORKER_RESULT.json')
    if exit_code != 0 or result['status'] != 'STUDENT_TRACE_COMMITTED':
        return dict(status='TECHNICAL_UNKNOWN' if result['opened'] else 'NOT_RUN',full_success=None,reason=result['status'])
    commit=read(out/'COMMITTED.json');episode=read(out/'episode.json');audit=read(out/'AUDIT.json')
    if commit['episode_sha256']!=sha(out/'episode.json') or commit['trace_sha256']!=sha(out/'trace.npz') or audit['status']!='INDEPENDENT_STUDENT_ARRAY_AND_CALL_AUDIT_PASS':
        raise ValueError('Committed trace integrity differs')
    return dict(status='VALID',full_success=episode['full_success'],termination=episode['termination'])


def run_phase(contract, registration, directory, phase, hooks):
    """Execute ready cases until STOP, budget or the first technical uncertainty.

    hooks.prepare(key, case) -> prepared base Path (must contain exact scope etc)
    hooks.reserve(started_path, base) -> actual provider persistence; must raise
        unless STARTED, dispatch and finite total budget are durably acknowledged.
    hooks.run(command, base, bound_seconds) -> child exit code, using the existing
        PID+creation-time supervisor; it must return only after verified child exit.
    hooks.persist(base, finished_path) -> actual archive+provider readback; raises
        on uncertainty, leaving STARTED but no DURABLE record, blocking successors.

    A restoration must bring all immutable records back from the same provider
    identity before calling. Opened/started cases without DURABLE stop; never retry.
    """
    validate_matrix(contract,registration)
    if phase not in ('development','confirmation'): raise ValueError('Separate phases required')
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    binding=directory/'MATRIX_BINDING.json'
    expected=dict(contract_id=contract['contract_id'])
    if binding.exists():
        if read(binding)!=expected:raise ValueError('Existing run identity differs')
    else:immutable(binding,expected)
    # Retain reservations even if a process died before its first native call.
    # No old cost is refunded based on a missing terminal record.
    starts=list(directory.glob('*/STARTED.json'))
    for started in starts:
        if not (started.parent/'DURABLE.json').exists():
            raise RuntimeError('Unresolved original attempt; no replay: '+started.parent.name)
        durable=read(started.parent/'DURABLE.json')
        if durable['finished_sha256'] != sha(started.parent/'FINISHED.json'):
            raise ValueError('Durable result identity differs')
        if read(started.parent/'FINISHED.json')['status'] != 'VALID':
            raise RuntimeError('Prior technical termination requires root decision; no automatic continuation')
    used=sum(read(p)['reserved_native_seconds'] for p in starts)
    count=len(starts)
    completed=[]
    for key,case in contract['cases'].items():
        if case['phase']!=phase or case['disposition']=='RETAINED_NO_REPLAY':continue
        case_dir=directory/key
        if (case_dir/'DURABLE.json').exists():continue
        if (directory/'STOP').exists():break
        base=Path(hooks.prepare(key,case))
        scope=read(base/'NATIVE_CONTRACT.json')
        from .contract import validate_case
        validate_case(base,scope)
        if scope['case_id']!=key or scope['matrix_contract_id']!=contract['contract_id']:
            raise ValueError('Prepared wrong matrix case or contract')
        reserve=scope['technical_native_seconds_cap']+scope['audit_seconds']+scope['pack_seconds']
        budget=contract['budget']
        if count+1>budget['max_new_cases'] or used+reserve>budget['max_new_native_seconds']:
            break
        # The root must use one shared run directory across separate phase calls;
        # existing starts count against the common matrix budget.
        case_dir.mkdir(exist_ok=False)
        start=dict(case_id=key,matrix_contract_id=contract['contract_id'],reserved_native_seconds=reserve,
                   model_id=case['model_id'],root=case['root'],phase=phase,state='ATTEMPT_RESERVED_NO_REPLAY')
        immutable(case_dir/'STARTED.json',start)
        hooks.reserve(case_dir/'STARTED.json',base)
        count+=1;used+=reserve
        code=hooks.run([sys.executable,'-m',MODULE,'--base',str(base)],base,reserve)
        outcome=classify(base,code)
        final=dict(start,**outcome,exit_code=code)
        immutable(case_dir/'FINISHED.json',final)
        hooks.persist(base,case_dir/'FINISHED.json')
        immutable(case_dir/'DURABLE.json',dict(finished_sha256=sha(case_dir/'FINISHED.json')))
        completed.append(final)
        if outcome['status']!='VALID':break
    return completed
