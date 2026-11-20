"""Finite candidate phases over the unchanged successor010 scientific scope."""
from copy import deepcopy
from importlib import import_module
from pathlib import Path

from ..job_prepare004 import block_job
from ..job_prepare004.entry_block import sha
from ..native_matrix001.contract import validate_matrix
from ..provider_persistence010.entry import source_bindings as original_sources
from ..successor_scope010.scope import verify_successor, REMAINING_KEYS

digest = block_job.digest
MODELS = tuple(block_job.DIAGNOSTIC_MODELS)
PIPELINE = 'doastra.b1.phased011.pipeline.v1'
PHASE = 'doastra.b1.phased011.phase.v1'
BUDGET = dict(status='NOT_ADMITTED', max_job_seconds=2400, closeout_seconds=900,
              measured_setup_seconds=None, measured_admission_seconds=None,
              qualification_evidence_sha256=None)


def sources():
    values = original_sources()
    for leaf in ('__init__', 'contracts', 'evidence', 'runner', 'worker'):
        module = import_module(__package__ if leaf == '__init__' else __package__ + '.' + leaf)
        values[module.__name__] = sha(module.__file__)
    return dict(sorted(values.items()))


def verify_sources(root, expected):
    if expected != sources():
        raise ValueError('Exact current phase lifecycle sources differ')
    root = Path(root).resolve()
    for name, checksum in expected.items():
        module = import_module(name)
        relative = name.replace('.', '/') + ('/__init__.py' if hasattr(module, '__path__') else '.py')
        path = (root / relative).resolve()
        path.relative_to(root)
        if sha(path) != checksum:
            raise ValueError('Frozen phase code root differs: ' + relative)


def seal(value, key):
    value[key] = digest({k: v for k, v in value.items() if k != key})
    return value


def partition(batches, expected):
    batches = [list(batch) for batch in batches]
    flat = [item for batch in batches for item in batch]
    if not batches or any(not batch for batch in batches) or flat != list(expected):
        raise ValueError('Disjoint ordered partition of the exact original scope required')
    return batches


def build_pipeline(successor, registration, *, diagnostic_batches=None, native_batches=None,
                   fixture_only=False):
    verify_successor(successor, registration)
    if type(fixture_only) is not bool:
        raise ValueError('Explicit fixture marker required')
    # These are candidate partitions, never a statement that either phase fits.
    db = partition(diagnostic_batches or [MODELS], MODELS)
    nb = partition(native_batches or [REMAINING_KEYS], REMAINING_KEYS)
    plan = ([dict(kind='diagnostic', identities=batch) for batch in db] +
            [dict(kind='native', identities=batch) for batch in nb])
    value = dict(schema=PIPELINE, authority=block_job.AUTHORITY, fixture_only=fixture_only,
        successor=deepcopy(successor), registration_contract_id=registration['contract_id'],
        sources=sources(), plan=plan, budget=deepcopy(BUDGET),
        candidate_max_pipeline_wall_seconds=2400 * len(plan),
        accounting=dict(prior_diagnostic_queries_exact=None,
            prior_diagnostic_queries_known_lower_bound=160, new_diagnostic_queries_cap=80,
            historical_native_seconds=successor['matrix_blueprint']['budget']['historical_native_seconds'],
            new_native_seconds_cap=1250, new_native_cases_cap=5,
            max_total_native_seconds=successor['matrix_blueprint']['budget']['max_total_native_seconds']),
        optimizer_updates=0, confirmation_cells_opened=0)
    seal(value, 'pipeline_id')
    validate_pipeline(value, registration)
    return value


def validate_pipeline(value, registration):
    if value['schema'] != PIPELINE or value['pipeline_id'] != digest({k: v for k, v in value.items() if k != 'pipeline_id'}):
        raise ValueError('Frozen phase pipeline identity differs')
    if type(value['fixture_only']) is not bool or value['authority'] != block_job.AUTHORITY:
        raise ValueError('Pipeline authority/fixture marker differs')
    verify_successor(value['successor'], registration)
    if value['registration_contract_id'] != registration['contract_id']:
        raise ValueError('Original registration differs')
    plan = value['plan']
    if any(p['kind'] not in ('diagnostic', 'native') for p in plan):
        raise ValueError('Only diagnostic/native phase kinds allowed')
    if [p['kind'] for p in plan] != sorted([p['kind'] for p in plan]):
        raise ValueError('All diagnostics precede every native phase')
    partition([p['identities'] for p in plan if p['kind'] == 'diagnostic'], MODELS)
    partition([p['identities'] for p in plan if p['kind'] == 'native'], REMAINING_KEYS)
    expected = dict(prior_diagnostic_queries_exact=None, prior_diagnostic_queries_known_lower_bound=160,
        new_diagnostic_queries_cap=80,
        historical_native_seconds=block_job.MATRIX_BUDGET['historical_native_seconds'] + 250,
        new_native_seconds_cap=1250, new_native_cases_cap=5,
        max_total_native_seconds=block_job.MATRIX_BUDGET['max_total_native_seconds'])
    if value['accounting'] != expected or value['optimizer_updates'] != 0 or value['confirmation_cells_opened'] != 0:
        raise ValueError('Original costs/scope cannot be refunded or expanded')
    if value['budget'] != BUDGET:
        raise ValueError('No measured VM budget: phase remains NOT_ADMITTED,2400/900 unchanged')
    if value['candidate_max_pipeline_wall_seconds'] != 2400 * len(plan):
        raise ValueError('Finite candidate pipeline wall envelope differs')
    if value['sources'] != sources():
        raise ValueError('Actual phase sources differ')
    return value


def build_phase(pipeline, registration, index, *, staging_sha256):
    validate_pipeline(pipeline, registration)
    if type(index) is not int or not 0 <= index < len(pipeline['plan']) or not staging_sha256:
        raise ValueError('Exact candidate phase index and staging identity required')
    row = pipeline['plan'][index]
    successor = pipeline['successor']
    value = dict(schema=PHASE, pipeline=deepcopy(pipeline), phase_index=index,
        phase_kind=row['kind'], identities=list(row['identities']), budget=deepcopy(BUDGET),
        staging_sha256=staging_sha256, fixture_only=pipeline['fixture_only'],
        matrix_blueprint=deepcopy(successor['matrix_blueprint']),
        diagnostics={m: deepcopy(successor['diagnostics'][m]) for m in row['identities']}
                    if row['kind'] == 'diagnostic' else {})
    return seal(value, 'job_id')


def validate_phase(job, registration):
    if job['schema'] != PHASE or job['job_id'] != digest({k: v for k, v in job.items() if k != 'job_id'}):
        raise ValueError('Frozen versioned phase identity differs')
    expected = build_phase(job['pipeline'], registration, job['phase_index'], staging_sha256=job['staging_sha256'])
    if job != expected:
        raise ValueError('Exact assigned phase; no diagnostic/native scope replacement')
    return job


def provenance(job, model_id):
    if model_id not in job['diagnostics']:
        raise ValueError('Model is not assigned to this diagnostic phase')
    pipeline = job['pipeline']
    matrix = pipeline['successor']['matrix_blueprint']
    model = matrix['models'][model_id]
    return dict(schema='doastra.b1.phased011.diagnostic_provenance.v1',
        pipeline_id=pipeline['pipeline_id'], producer_job_id=job['job_id'], model_id=model_id,
        staging_sha256=job['staging_sha256'],
        inference_seed=job['diagnostics'][model_id]['inference_seed'], attempted_queries=16,
        model=deepcopy(model), checkpoint_sha256=matrix['checkpoint_sha256'][model_id],
        execution_deployment=deepcopy(matrix['execution_deployment']),
        phase_sources=deepcopy(pipeline['sources']),
        teacher_contract_sha256=import_module('..native_matrix001.model_diagnostics', __package__).CONTRACT_SHA,
        fixture_only=job['fixture_only'], native_calls=0, optimizer_updates=0)


def native_matrix(pipeline, registration, diagnostic_refs, prior_outcomes):
    """Cumulative derived matrix; previous reserved cells become retained."""
    validate_pipeline(pipeline, registration)
    if set(diagnostic_refs) != set(MODELS):
        raise ValueError('All five newly qualified diagnostic references required')
    matrix = deepcopy(pipeline['successor']['matrix_blueprint'])
    matrix['offline16'].update(deepcopy(diagnostic_refs))
    if len(prior_outcomes) > 5 or len({r['case_id'] for r in prior_outcomes}) != len(prior_outcomes):
        raise ValueError('Duplicate/excess native reservation')
    for row in prior_outcomes:
        key = row['case_id']
        if key not in REMAINING_KEYS or row['reserved_native_seconds'] != 250 or row['status'] != 'VALID':
            raise ValueError('No continuation after uncertain/nonvalid original native attempt')
        matrix['cases'][key]['disposition'] = 'RETAINED_NO_REPLAY'
        matrix['cases'][key]['exposure_evidence_sha256'] = row['continuation_sha256']
    n = len(prior_outcomes)
    matrix['budget']['historical_native_seconds'] += 250 * n
    matrix['budget']['max_new_native_seconds'] -= 250 * n
    matrix['budget']['max_new_cases'] -= n
    seal(matrix, 'contract_id')
    validate_matrix(matrix, registration)
    return matrix
