"""Bounded unit execution core; no CLI or formal dispatch admission yet.

The caller must independently admit the runtime and provider predecessor before
calling execute. A local capsule is explicitly not a provider-committed result.
"""
import json
import math
from pathlib import Path
import signal
import time
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read, sha
from research.b1_exposure_screen_20261025.staging import CONTRACT_ID
from .segment_schedule import ORDER, build
from .segment_backend import Backend


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _history(backend, expected):
    history=backend.history
    if ([row.get('step') for row in history]!=expected
            or any(set(row)!={'step','l1'} or not _finite(row['l1']) for row in history)):
        raise ValueError('Original validation history differs')


def execute(dataset, output, unit, *, runtime_revision_sha256, seconds,
            save_reserve_seconds, predecessor=None, factory=Backend, clock=time.monotonic):
    """Execute one registered unit; callers cannot expand its update count.

    STOP/SIGINT are honored between model operations. Partial capsules preserve
    state for explicit recovery but never admit an automatic successor. The
    external owned-child supervisor must enforce a hard bound on hung operations.
    """
    dataset=Path(dataset);output=Path(output)
    prefix=dict(status='TWO_EXTERNAL_MODELS_VERIFIED_NOT_LAUNCH_ADMISSION',
        remaining_models=ORDER,historical_formal_updates=20000,remaining_formal_updates=40000,
        new_run_completed=[],new_run_optimizer_updates=0)
    allowed=build(read(dataset/'cubeplace_contract.json'),prefix)['units']
    if unit not in allowed:raise ValueError('Exact remaining-model unit required')
    if (not isinstance(runtime_revision_sha256,str) or len(runtime_revision_sha256)!=64
            or any(c not in '0123456789abcdef' for c in runtime_revision_sha256)
            or not _finite(seconds) or not _finite(save_reserve_seconds)
            or not 0 < save_reserve_seconds < seconds <= 2400):
        raise ValueError('Explicit finite runtime identity and unit budget required')
    if unit['fresh_initialization']:
        if predecessor is not None:raise ValueError('Fresh original model forbids warmstart')
    else:
        if (not isinstance(predecessor,dict)
                or set(predecessor)!={'unit_id','capsule','capsule_sha256','source_acceptance_sha256'}
                or predecessor['unit_id']!=unit['restore_from']):
            raise ValueError('Exact same-model predecessor required')
        for key in ('capsule_sha256','source_acceptance_sha256'):
            v=predecessor[key]
            if not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v):
                raise ValueError('Explicit predecessor hashes required')
        if sha(predecessor['capsule'])!=predecessor['capsule_sha256']:
            raise ValueError('Predecessor capsule differs')
    identity=digest(dict(contract_id=CONTRACT_ID,model=unit['model'],
        runtime_revision_sha256=runtime_revision_sha256))
    output.mkdir(parents=True,exist_ok=False)
    started=clock();backend=None;stop=False
    info=dict(unit=unit,identity=identity,runtime_revision_sha256=runtime_revision_sha256,
        construction_attempts=0,update_attempts=0,update_returns=0,
        validation_attempts=0,validation_returns=0,step=unit['start_step'],
        seconds=seconds,save_reserve_seconds=save_reserve_seconds,
        provider_committed=False,successor_admitted=False,status='STARTED')
    atomic(output/'INTENT.json',info)
    def event(kind,**fields):
        row=dict(event=kind,unit_id=unit['id'],elapsed_s=clock()-started,
            step=info['step'],update_attempts=info['update_attempts'],
            update_returns=info['update_returns'],**fields)
        with (output/'EVENTS.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
    def pause_reason(*, include_reserve=True):
        if stop:return 'SIGINT'
        if (output/'STOP').exists():return 'SCOPED_STOP'
        elapsed=clock()-started
        if elapsed>=seconds:return 'UNIT_HARD_DEADLINE'
        if include_reserve and elapsed>=seconds-save_reserve_seconds:return 'UNIT_DEADLINE_RESERVE'
        return None
    def interrupted():
        return pause_reason() is not None
    def request_pause(*unused):
        nonlocal stop
        stop=True
    previous_handler=signal.signal(signal.SIGINT,request_pause)
    def save_local(status):
        receipt=backend.save(output/'state.pt',backend.prior_elapsed+clock()-started)
        if status=='UNIT_LOCAL_COMPLETE_PENDING_PROVIDER' and pause_reason(include_reserve=False):
            status='PAUSED_COMPLETE_LOCAL_ONLY'
        info.update(status=status,step=backend.step,capsule=receipt,
            validation_history=backend.history,elapsed_s=clock()-started)
        atomic(output/'LOCAL_CAPSULE.json',dict(receipt,identity=identity,
            unit_id=unit['id'],status=status,provider_committed=False,successor_admitted=False))
        event('LOCAL_CAPSULE_SAVED',capsule_sha256=receipt['sha256'])
    try:
        if interrupted():
            info['status']='PAUSED_BEFORE_CONSTRUCTION';return info
        info['construction_attempts']=1;event('CONSTRUCTION_STARTED')
        backend=factory(dataset,unit['model'],identity)
        atomic(output/'RUNTIME.json',backend.platform)
        if predecessor is not None:
            if backend.restore(predecessor['capsule'],predecessor['capsule_sha256'])!=unit['start_step']:
                raise ValueError('Restored cursor differs')
            atomic(output/'PREDECESSOR.json',predecessor)
        if backend.step!=unit['start_step']:raise ValueError('Initial cursor differs')
        _history(backend,unit['required_history_before'])
        while backend.step<unit['end_step']:
            if interrupted():
                save_local('PAUSED_LOCAL_ONLY');return info
            info['update_attempts']+=1;event('UPDATE_STARTED')
            metrics=backend.update();info['update_returns']+=1;info['step']=backend.step
            if (backend.step!=unit['start_step']+info['update_returns']
                    or set(metrics)!={'loss','gradient_norm','elapsed_s','sampled_windows'}
                    or metrics['sampled_windows']!=4 or not all(_finite(v) for v in metrics.values())):
                raise ValueError('Original update result/cursor differs')
            event('UPDATE_RETURNED',metrics=metrics)
        if interrupted():
            save_local('PAUSED_LOCAL_ONLY');return info
        # Initial0 and every1000 boundary use the original RNG-preserving validator.
        info['validation_attempts']=1;event('VALIDATION_STARTED')
        value=backend.validate();info['validation_returns']=1
        if not _finite(value):raise ValueError('Nonfinite original validation')
        _history(backend,unit['required_history_after'])
        event('VALIDATION_RETURNED',l1=value)
        save_local('UNIT_LOCAL_COMPLETE_PENDING_PROVIDER')
        return info
    except BaseException as error:
        info.update(status='FAILED_NO_AUTOMATIC_REPLAY',error_type=type(error).__name__)
        # Never certify an in-flight/failed update as resumable. Its start/return
        # journal and consumed cost remain available for explicit reconciliation.
        event('FAILED',error_type=type(error).__name__)
        raise
    finally:
        reason=pause_reason(include_reserve=info['status']!='UNIT_LOCAL_COMPLETE_PENDING_PROVIDER')
        info.update(stop_requested=reason is not None,pause_reason=reason)
        if reason and info['status']=='UNIT_LOCAL_COMPLETE_PENDING_PROVIDER':
            info['status']='PAUSED_COMPLETE_LOCAL_ONLY'
        info['elapsed_s']=clock()-started
        atomic(output/'TERMINAL.json',info)
        signal.signal(signal.SIGINT,previous_handler)
