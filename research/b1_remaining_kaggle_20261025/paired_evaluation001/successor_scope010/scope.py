"""Carry terminal exposure and reserved costs into a fresh five-cell B1 job.

This transforms a blueprint, not the old run. Provider binding/staging and actual
source hashes still have to be frozen by the new entry before this can execute.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from ..job_prepare004 import block_job
from ..native_matrix001.contract import validate_matrix
from ..native_matrix001.evaluation_job import validate_job

UNKNOWN_KEY = 'dose30_seed886101_root941000'
HISTORICAL_KEY = 'dose30_seed886101_root941001'
REMAINING_KEYS = tuple(k for k in block_job.block_case_keys() if k != UNKNOWN_KEY)


def file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def reconcile_009(path):
    """Read the immutable terminal receipt; absence never establishes zero cost."""
    result = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    outcomes = result.get('native_outcomes')
    if not isinstance(outcomes, list) or len(outcomes) != 1:
        raise ValueError('Exact single terminal outcome from attempt009 required')
    row = outcomes[0]
    if (row.get('case_id'), row.get('state'), row.get('status'),
        row.get('reason'), row.get('reserved_native_seconds')) != (
            UNKNOWN_KEY, 'ATTEMPT_RESERVED_NO_REPLAY', 'TECHNICAL_UNKNOWN',
            'MISSING_WORKER_TERMINAL', 250):
        raise ValueError('Attempt009 exposure differs; do not guess successor')
    states = result.get('receipts', {}).get('cases', {})
    if not states.get(UNKNOWN_KEY, {}).get('started'):
        raise ValueError('Original reservation evidence missing')
    for key in REMAINING_KEYS:
        state = states.get(key)
        if not isinstance(state, dict) or any(state.get(k) for k in ('started', 'finished', 'durable')):
            raise ValueError('Remaining case exposure is missing or already attempted: ' + key)
    if set(result.get('case_keys', ())) != set(block_job.block_case_keys()):
        raise ValueError('Original six-cell scope differs')
    return dict(terminal_receipt_sha256=file_sha(path), parent_job_id=result['job_id'],
                case_id=UNKNOWN_KEY, disposition='RETAINED_NO_REPLAY',
                retained_reserved_native_seconds=250,
                native_calls_observed=None,
                note='Reservation retained in full; missing terminal is not zero exposure')


def build_successor(parent_job, registration, terminal_receipt, *,
                    production_sources, staging_sha256, cost_evidence_sha256):
    """New identity, full360 blueprint, remaining5 of the same root, no refunds.

    The prior1500 native-second envelope is split into250 retained reservation
    and1250 prospective reservation. Diagnostic repeats have a distinct new80
    query allowance, and are not represented as the total historical spend.
    """
    validate_job(parent_job, registration)
    exposure = reconcile_009(terminal_receipt)
    if exposure['parent_job_id'] != parent_job['job_id']:
        raise ValueError('Terminal evidence belongs to another parent job')
    if not production_sources or not staging_sha256 or not cost_evidence_sha256:
        raise ValueError('Actual source, staging and prior-cost identities required')
    if production_sources == parent_job['production_sources']:
        raise ValueError('Fixed provider adapter must have a fresh source binding')
    child = deepcopy(parent_job)
    matrix = child['matrix_blueprint']
    case = matrix['cases'][UNKNOWN_KEY]
    if case['disposition'] != 'NOT_RUN_ADMITTED':
        raise ValueError('Parent case exposure already differs')
    case['disposition'] = 'RETAINED_NO_REPLAY'
    case['exposure_evidence_sha256'] = exposure['terminal_receipt_sha256']
    ordered = {key: matrix['cases'][key] for key in REMAINING_KEYS}
    ordered.update({key: value for key, value in matrix['cases'].items() if key not in ordered})
    matrix['cases'] = ordered
    budget = matrix['budget']
    if budget != block_job.MATRIX_BUDGET:
        raise ValueError('Only the exact original six-cell envelope is supported')
    budget['historical_native_seconds'] += 250
    budget['max_new_native_seconds'] -= 250
    budget['max_new_cases'] -= 1
    matrix['historical_cost_evidence_sha256'] = cost_evidence_sha256
    matrix['contract_id'] = block_job.digest({k: v for k, v in matrix.items() if k != 'contract_id'})
    child['production_sources'] = deepcopy(production_sources)
    child['staging_sha256'] = staging_sha256
    child['successor_scope'] = dict(
        schema='doastra.b1.successor_scope010.v1', authority=block_job.AUTHORITY,
        parent_job_id=parent_job['job_id'], retained_exposure=exposure,
        execution_case_keys=list(REMAINING_KEYS),
        cumulative_diagnostic_queries_exact=None,
        prior_diagnostic_queries_known_lower_bound=160,
        prior_diagnostic_cost_evidence_sha256=cost_evidence_sha256,
        new_diagnostic_queries_cap=80, confirmation_cells_opened=0,
        pairing_limit='seed886101 root941000 lacks the retained dose30 result; no complete three-seed contrast',
        readiness='SOURCE_AND_PROVIDER_BINDING_MUST_BE_VERIFIED_BEFORE_LAUNCH')
    child['job_id'] = block_job.digest({k: v for k, v in child.items() if k != 'job_id'})
    validate_matrix(matrix, registration)
    validate_job(child, registration)
    verify_successor(child, registration)
    return child


def verify_successor(job, registration):
    validate_job(job, registration)
    matrix = job['matrix_blueprint']
    declaration = job['successor_scope']
    if tuple(declaration['execution_case_keys']) != REMAINING_KEYS:
        raise ValueError('No replacement cases or roots')
    if tuple(matrix['cases'])[:5] != REMAINING_KEYS:
        raise ValueError('Execution order differs')
    for key in (UNKNOWN_KEY, HISTORICAL_KEY):
        if matrix['cases'][key]['disposition'] != 'RETAINED_NO_REPLAY':
            raise ValueError('Retained outcome cannot be reopened')
    for key in REMAINING_KEYS:
        if matrix['cases'][key]['disposition'] != 'NOT_RUN_ADMITTED':
            raise ValueError('Prospective case must be unattempted')
    budget = matrix['budget']
    original = block_job.MATRIX_BUDGET
    if (budget['max_new_cases'] != 5 or budget['max_new_native_seconds'] != 1250
            or budget['historical_native_seconds'] != original['historical_native_seconds'] + 250
            or budget['max_total_native_seconds'] != original['max_total_native_seconds']):
        raise ValueError('Original reserved cost cannot be refunded or expanded')
    if job['budget'] != block_job.JOB_BUDGET:
        raise ValueError('Finite complete job budget differs')
    if declaration['retained_exposure']['terminal_receipt_sha256'] != matrix['cases'][UNKNOWN_KEY]['exposure_evidence_sha256']:
        raise ValueError('Retained case is not bound to terminal evidence')
    return list(REMAINING_KEYS)
