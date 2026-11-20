"""Fail-closed lifecycle journal for one bounded Kaggle segment.

This is an operator ledger, not a provider client. A separate caller supplies
the SDK submission and terminal observations; this module forbids replay and
binds every observation to the exact source and budget intent.
"""
from pathlib import Path
import re
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read
from .segment_controller import _mutation_lock


def _hex(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Explicit hash required: ' + name)
    return value


def normalize_ref(value):
    if isinstance(value,str) and value.startswith('/code/'):
        value=value[len('/code/'):]
    if not isinstance(value,str) or not re.fullmatch(r'lotus30/[a-z0-9][a-z0-9-]*',value):
        raise ValueError('Exact private-account notebook ref required')
    return value


def publish_exact(path,value):
    """Complete an interrupted local journal write without replacing evidence."""
    path=Path(path)
    if path.exists():
        if read(path)!=value:raise ValueError('Existing journal conflicts: '+path.name)
    else:atomic(path,value)


def create(path, *, unit, kernel_ref, notebook_sha256, runtime_revision_sha256,
           budget_seconds, budget_snapshot_sha256):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    _hex(notebook_sha256, 'notebook_sha256'); _hex(runtime_revision_sha256, 'runtime_revision_sha256')
    _hex(budget_snapshot_sha256, 'budget_snapshot_sha256')
    if not isinstance(kernel_ref, str) or not kernel_ref.startswith('lotus30/'):
        raise ValueError('Fixed private Kaggle ref required')
    if type(budget_seconds) is not int or budget_seconds <= 0:
        raise ValueError('Positive bounded provider budget required')
    intent = dict(schema='b1.provider-lifecycle.v1', status='INTENT_CREATED', unit=unit,
                  kernel_ref=kernel_ref, notebook_sha256=notebook_sha256,
                  runtime_revision_sha256=runtime_revision_sha256,
                  budget_seconds=budget_seconds,
                  budget_snapshot_sha256=budget_snapshot_sha256,
                  automatic_replay=False, provider_calls=0)
    atomic(path/'INTENT.json', intent); atomic(path/'STATE.json', intent)
    return intent


def _state(path):
    value=read(Path(path)/'STATE.json')
    if value.get('schema')!='b1.provider-lifecycle.v1' or value.get('automatic_replay') is not False:
        raise ValueError('Unknown or replay-enabled lifecycle state')
    return value


def submit(path, *, kernel_id, version, ref):
    path=Path(path)
    with _mutation_lock(path/'STATE.json'):
        state=_state(path)
        ref=normalize_ref(ref)
        if (type(kernel_id) is not int or type(version) is not int
                or kernel_id <= 0 or version <= 0):
            raise ValueError('Submission identity differs from intent')
        result=dict(kernel_id=kernel_id,version=version,ref=ref)
        if state['status']=='SUBMITTED_UNVERIFIED':
            if read(path/'SUBMISSION.json')!=result:raise ValueError('Existing submission conflicts; no replay')
            return state
        if state['status']!='INTENT_CREATED' or state['provider_calls']!=0:
            raise ValueError('Existing submission requires reconciliation; no replay')
        if ref!=state['kernel_ref']:
            # Kaggle may derive the final slug from the title. Only its saved
            # response can establish that new identity; source is still unverified.
            raw=read(path/'SAVE_RESPONSE.json') if (path/'SAVE_RESPONSE.json').exists() else {}
            if (raw.get('kernelId'),raw.get('versionNumber'),normalize_ref(raw.get('ref'))) != (kernel_id,version,ref):
                raise ValueError('Canonical submission identity lacks saved provider response')
        publish_exact(path/'SUBMISSION.json',result)
        state.update(status='SUBMITTED_UNVERIFIED',provider_calls=1,
                     submission_sha256=digest(result))
        atomic(path/'STATE.json',state,replace=True)
        return state


def save_once(path, send):
    """One SDK call, with a durable attempt before it and raw response before parsing.

    An exception or host crash leaves the attempt for reconciliation, never retry.
    send is the already configured SDK operation; this does not grant admission.
    """
    path=Path(path)
    with _mutation_lock(path/'STATE.json'):
        state=_state(path)
        if state['status']!='INTENT_CREATED' or (path/'SAVE_ATTEMPT.json').exists():
            raise ValueError('Existing save attempt requires reconciliation; no replay')
        atomic(path/'SAVE_ATTEMPT.json',dict(kernel_ref=state['kernel_ref'],automatic_replay=False))
        try:
            raw=send()
            atomic(path/'SAVE_RESPONSE.json',raw)
        except BaseException as error:
            atomic(path/'SAVE_ERROR.json',dict(status='UNKNOWN_RECONCILE_NO_RETRY',error_type=type(error).__name__))
            raise
    return reconcile_save(path)


def reconcile_save(path):
    """Recover a received response after interruption; makes no provider call."""
    path=Path(path)
    if not (path/'SAVE_ATTEMPT.json').is_file():
        raise ValueError('Saved attempt required')
    raw=read(path/'SAVE_RESPONSE.json')
    return submit(path,kernel_id=raw['kernelId'],version=raw['versionNumber'],ref=raw['ref'])


def terminal(path, *, kernel_id, version, status):
    path=Path(path)
    with _mutation_lock(path/'STATE.json'):
        state=_state(path)
        result=dict(kernel_id=kernel_id,version=version,status=status)
        if state['status']=='TERMINAL_'+status:
            publish_exact(path/'TERMINAL.json',result)
            return state
        if state['status']!='SUBMITTED_UNVERIFIED':
            raise ValueError('Terminal observation is out of lifecycle order')
        submission=read(path/'SUBMISSION.json')
        if (kernel_id,version)!=(submission['kernel_id'],submission['version']):
            raise ValueError('Terminal provider identity differs')
        if status not in ('COMPLETE','ERROR','CANCELLED'):
            raise ValueError('Unknown provider terminal status')
        publish_exact(path/'TERMINAL.json',result)
        state.update(status='TERMINAL_'+status,terminal_sha256=digest(result))
        atomic(path/'STATE.json',state,replace=True)
        return state


def collect(path, *, archive_sha256, archive_bytes, source_verified):
    path=Path(path)
    with _mutation_lock(path/'STATE.json'):
        state=_state(path)
        if state['status'] not in ('TERMINAL_COMPLETE','COLLECTED_READY_FOR_ACCEPTANCE'):
            raise ValueError('Only COMPLETE terminal can be collected')
        if source_verified is not True:
            raise ValueError('Source verification required before collection')
        _hex(archive_sha256,'archive_sha256')
        if type(archive_bytes) is not int or archive_bytes <= 0:
            raise ValueError('Positive archive size required')
        result=dict(archive_sha256=archive_sha256,archive_bytes=archive_bytes,
                    source_verified=True,status='COLLECTED_READY_FOR_ACCEPTANCE')
        publish_exact(path/'COLLECTED.json',result)
        state.update(status=result['status'],collection_sha256=digest(result))
        atomic(path/'STATE.json',state,replace=True)
        return state


def read_state(path):
    return _state(path)
