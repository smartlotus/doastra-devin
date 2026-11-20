"""Persistent host-side controller for the prospective B1 segment route.

This module advances only after a source-bound, full-byte segment acceptance
receipt is supplied by the host. It performs no Kaggle calls and never retries
an unknown provider operation. Formal campaign admission remains a separate
gate from scientific result acceptance.
"""
from pathlib import Path
import contextlib
import os
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic, digest, read, sha
from .segment_schedule import build

STATUS_READY = 'READY_FOR_FIRST_SEGMENT'
STATUS_NEXT = 'READY_FOR_NEXT_SEGMENT'
STATUS_STOPPED = 'STOP_REQUESTED_NO_SUCCESSOR'
STATUS_COMPLETE = 'ALL_SEGMENTS_ACCEPTED_NOT_SCIENTIFIC_RESULT'


def _hash(value):
    return digest(value)


@contextlib.contextmanager
def _mutation_lock(path):
    """Fail closed if another writer or an interrupted writer owns the state."""
    lock = Path(path).with_name(Path(path).name + '.lock')
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise ValueError('Concurrent controller mutation requires reconciliation') from error
    try:
        os.write(fd, str(os.getpid()).encode('ascii'))
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)


def initialize(path, *, contract, prefix, runtime_revision_sha256, budget):
    """Create a new controller state without overwriting an existing campaign."""
    path = Path(path)
    if path.exists():
        raise FileExistsError('Existing controller state requires reconciliation')
    if (not isinstance(runtime_revision_sha256, str) or len(runtime_revision_sha256) != 64
            or any(c not in '0123456789abcdef' for c in runtime_revision_sha256)):
        raise ValueError('Explicit runtime revision hash required')
    if type(budget) is not int or budget <= 0:
        raise ValueError('Positive finite campaign budget required')
    schedule = build(contract, prefix)
    state = dict(schema='b1.segment-controller.v1', status=STATUS_READY,
                 schedule_sha256=_hash(schedule), contract_id=schedule['contract_id'],
                 runtime_revision_sha256=runtime_revision_sha256, budget=budget,
                 automatic_replay=False, stop_requested=False, next_index=0,
                 committed_units=[], provider_operations=[], formal_result=False)
    atomic(path, state)
    return state


def load(path):
    state = read(path)
    if state.get('schema') != 'b1.segment-controller.v1' or state.get('automatic_replay') is not False:
        raise ValueError('Unknown or replay-enabled controller state')
    if state.get('stop_requested') and state.get('status') != STATUS_STOPPED:
        raise ValueError('Stop state is inconsistent')
    return state


def request_stop(path):
    with _mutation_lock(path):
        state = load(path)
        if state['status'] == STATUS_COMPLETE:
            return state
        if state['status'] == STATUS_STOPPED:
            return state
        state['stop_requested'] = True
        state['status'] = STATUS_STOPPED
        atomic(path, state, replace=True)
        return state


def next_unit(path, *, contract, prefix):
    state = load(path)
    if state['status'] in (STATUS_STOPPED, STATUS_COMPLETE):
        return None
    schedule = build(contract, prefix)
    if _hash(schedule) != state['schedule_sha256']:
        raise ValueError('Current schedule differs from controller binding')
    if state['next_index'] >= len(schedule['units']):
        return None
    if state['status'] not in (STATUS_READY, STATUS_NEXT):
        raise ValueError('Controller is not ready to dispatch a unit')
    return schedule['units'][state['next_index']]


def accept(path, *, contract, prefix, receipt, operation=None):
    """Commit one already-verified segment receipt and expose only its successor."""
    with _mutation_lock(path):
        state = load(path)
        if operation is not None:
            # Recovery after the controller write succeeded but the caller lost
            # its response. Never admit another unit or clear a later STOP.
            matches = [row for row in state['provider_operations']
                       if row['unit_id'] == receipt['unit']['id']]
            if len(matches) != 1 or matches[0] != operation:
                raise ValueError('Exact registered provider operation required')
            if (operation.get('receipt_sha256') != digest(receipt)
                    or operation.get('provider') != receipt.get('provider')):
                raise ValueError('Receipt differs from verified provider operation')
            prior = [row for row in state['committed_units']
                     if row['unit_id'] == receipt['unit']['id']]
            if prior:
                if (len(prior) != 1 or prior[0]['receipt_sha256'] != digest(receipt)
                        or prior[0].get('operation_sha256') != digest(operation)):
                    raise ValueError('Existing controller commitment conflicts')
                return state
        if state['stop_requested'] or state['status'] in (STATUS_STOPPED, STATUS_COMPLETE):
            raise ValueError('Controller forbids successor admission after stop/completion')
        schedule = build(contract, prefix)
        if (state['contract_id'] != schedule['contract_id']
                or _hash(schedule) != state['schedule_sha256']):
            raise ValueError('Current schedule differs from controller binding')
        index = state['next_index']
        if index >= len(schedule['units']):
            raise ValueError('No uncommitted unit remains')
        unit = schedule['units'][index]
        pending = [row for row in state['provider_operations'] if row['unit_id'] == unit['id']]
        if pending and (len(pending) != 1 or pending[0] != operation
                        or operation.get('status') != 'COLLECTED_AND_RELEASE_VERIFIED'):
            raise ValueError('Registered operation requires collected and released commitment')
        if operation is not None and not pending:
            raise ValueError('Unregistered operation cannot commit')
        required = {'status', 'tier', 'unit', 'identity', 'runtime_revision_sha256', 'predecessor',
                    'archive_sha256', 'capsule_sha256', 'capsule_bytes',
                    'provider_artifact_verified', 'successor_admitted'}
        if not isinstance(receipt, dict) or not required <= set(receipt):
            raise ValueError('Complete source-bound acceptance receipt required')
        expected_identity = digest(dict(contract_id=state['contract_id'], model=unit['model'],
                                        runtime_revision_sha256=state['runtime_revision_sha256']))
        if (receipt['status'] != 'KAGGLE_SEGMENT_FULL_STATE_ACCEPTED_NOT_CAMPAIGN_ADMISSION'
                or receipt['tier'] != 'KAGGLE_VERSIONED_OUTPUT_FULL_BYTE_HOST_READBACK'
                or receipt['unit'] != unit
                or receipt['identity'] != expected_identity
                or receipt['runtime_revision_sha256'] != state['runtime_revision_sha256']
                or receipt['provider_artifact_verified'] is not True
                or receipt['successor_admitted'] is not False
                or not all(isinstance(receipt[k], str) and len(receipt[k]) == 64
                           for k in ('identity', 'archive_sha256', 'capsule_sha256'))
                or type(receipt['capsule_bytes']) is not int or receipt['capsule_bytes'] <= 0):
            raise ValueError('Acceptance receipt is not bound to the next exact unit')
        if unit['fresh_initialization']:
            if receipt['predecessor'] is not None:
                raise ValueError('Fresh initialization receipt contains a predecessor')
        else:
            previous = state['committed_units'][-1]
            predecessor = receipt['predecessor']
            if (not isinstance(predecessor, dict)
                    or predecessor.get('unit_id') != unit['restore_from']
                    or predecessor.get('capsule_sha256') != previous['capsule_sha256']):
                raise ValueError('Training receipt predecessor differs from committed unit')
        if index == 0 and unit['fresh_initialization'] is not True:
            raise ValueError('First controller unit must be fresh initialization')
        committed = dict(index=index, unit_id=unit['id'], receipt_sha256=_hash(receipt),
                         archive_sha256=receipt['archive_sha256'], capsule_sha256=receipt['capsule_sha256'],
                         capsule_bytes=receipt['capsule_bytes'])
        if operation is not None:
            committed.update(operation_sha256=digest(operation),
                             receipt_file_sha256=operation['receipt_file_sha256'],
                             release_sha256=operation['release_sha256'])
        state['committed_units'].append(committed)
        state['next_index'] = index + 1
        state['status'] = STATUS_COMPLETE if state['next_index'] == len(schedule['units']) else STATUS_NEXT
        state['formal_result'] = False
        atomic(path, state, replace=True)
        return state


def export_state(path):
    """Return a stable, read-only operator/export view of the controller."""
    state = load(path)
    return dict(status=state['status'], next_index=state['next_index'],
                committed_units=len(state['committed_units']),
                stop_requested=state['stop_requested'],
                automatic_replay=state['automatic_replay'],
                formal_result=state['formal_result'],
                runtime_revision_sha256=state['runtime_revision_sha256'])
