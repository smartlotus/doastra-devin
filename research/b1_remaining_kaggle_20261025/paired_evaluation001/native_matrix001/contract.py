"""Exact per-case adaptation, with an externally frozen full-matrix admission.

No provider calls here. The root controller supplies reconciled exposure, six
verified FreshStudent bindings, explicit finite runtime budgets and source hashes.
"""
from copy import deepcopy
from pathlib import Path
from research.b1_cloud_eval_20261021.adapter import read, sha, digest
from research.b1_remaining_kaggle_20261025.paired_evaluation001.prepare import matrix

HISTORICAL = ('dose30_seed886101', 941001)
SCHEMA = 'doastra.b1.native_matrix.v1'


def case_id(model_id, root):
    return model_id + '_root' + str(root)


def validate_matrix(contract, registration):
    if contract['schema'] != SCHEMA or contract['status'] != 'FROZEN_ADMITTED_MATRIX':
        raise ValueError('Root-owned frozen admission required')
    if contract['registration_contract_id'] != registration['contract_id']:
        raise ValueError('Registration identity differs')
    if contract['contract_id'] != digest({k:v for k,v in contract.items() if k != 'contract_id'}):
        raise ValueError('Matrix digest differs')
    if registration['contract_id'] != digest({k:v for k,v in registration.items() if k!='contract_id'}):
        raise ValueError('Original registration content differs')
    cases = matrix(registration)
    expected = {case_id(r['model_id'], r['root']):r for r in cases}
    if set(contract['cases']) != set(expected):
        raise ValueError('Exactly all 360 registered cells must remain represented')
    model_ids = {r['model_id'] for r in cases}
    if set(contract['models']) != model_ids:
        raise ValueError('All six final models must be frozen before any confirmation')
    for key, row in expected.items():
        actual = contract['cases'][key]
        if (actual['model_id'], actual['root'], actual['phase']) != (row['model_id'], row['root'], row['phase']):
            raise ValueError('Case identity differs')
        if type(actual['inference_seed']) is not int:
            raise ValueError('Explicit prospective inference seed required')
        if not actual.get('exposure_evidence_sha256'):
            raise ValueError('Current exposure reconciliation required for every case')
        if actual['disposition'] not in ('NOT_RUN_ADMITTED', 'RETAINED_NO_REPLAY'):
            raise ValueError('Unreconciled exposure')
    old = contract['cases'][case_id(*HISTORICAL)]
    if old['disposition'] != 'RETAINED_NO_REPLAY':
        raise ValueError('Historical 941001 attempt cannot be replayed')
    for model_id, expected_model in contract['models'].items():
        item = expected_model['item']
        if model_id != f"dose{item['dose']}_seed{item['seed']}" or item['dose'] not in (30,120) or item['seed'] not in (886101,886102,886103):
            raise ValueError('Model identity differs')
    for key in ('analysis_sha256','native_template_sha256','original_single_scope_sha256','historical_cost_evidence_sha256'):
        if not contract.get(key): raise ValueError('Missing binding: '+key)
    budget = contract['budget']
    import math
    for key in ('max_new_cases','max_new_native_seconds','historical_native_seconds','max_total_native_seconds'):
        if type(budget[key]) not in (int,float) or not math.isfinite(budget[key]) or budget[key] < 0:
            raise ValueError('Explicit finite cumulative budget required')
    if type(budget['max_new_cases']) is not int or budget['max_new_cases'] > 359:
        raise ValueError('No replay/replacement allowance')
    if budget['historical_native_seconds'] + budget['max_new_native_seconds'] > budget['max_total_native_seconds']:
        raise ValueError('Historical cost cannot be refunded')
    return expected


def make_scope(contract, registration, key, template, single_scope, source_files):
    import numpy as np
    from . import worker, native_audit, deployment_binding, diagnostic_evidence
    validate_matrix(contract, registration)
    if source_files != contract['native_source_files']:
        raise ValueError('Native source closure differs from matrix freeze')
    case = contract['cases'][key]
    if case['disposition'] != 'NOT_RUN_ADMITTED': raise ValueError('No replay of retained cases')
    model = contract['models'][case['model_id']]
    # Keep exact native/action and single-root technical bounds. This does not
    # multiply the historical run budget; aggregate prospective budget is separate.
    scope = {k:deepcopy(template[k]) for k in ('task_spec','qualification_caps','reset_caps','step_caps','required_native_packages')}
    delivery = single_scope['student_delivery']
    scope.update({k:deepcopy(delivery[k]) for k in ('caps','technical_native_seconds_cap','audit_seconds','pack_seconds')})
    rng=np.random.default_rng(case['root'])
    scope.update(status='FROZEN_MATRIX_CASE',root=case['root'],phase=case['phase'],model_id=case['model_id'],max_controls=240,
        inference_seed=case['inference_seed'],matrix_contract_id=contract['contract_id'],case_id=key,
        initial_object_xy=(np.array([.24,0.])+rng.uniform(-.008,.008,2)).tolist(),
        initial_goal_xy=(np.array([.24,.065])+rng.uniform(-.008,.008,2)).tolist(),
        model_sha256=model['model_sha256'],stats_sha256=model['shared_stats_sha256'],
        checkpoint_sha256=contract['checkpoint_sha256'][case['model_id']],
        data_contract_id=model['data_contract_id'],inference_contract_id=model['inference_contract_id'],
        source_files=source_files,worker_sha256=sha(worker.__file__),audit_sha256=sha(native_audit.__file__),
        execution_deployment=deepcopy(contract['execution_deployment']),
        deployment_verifier_sha256=sha(deployment_binding.__file__),
        diagnostic_verifier_sha256=sha(diagnostic_evidence.__file__),
        release_eligible=False)
    return scope


def validate_case(base, scope):
    base=Path(base)
    contract=read(base/'MATRIX_CONTRACT.json');registration=read(base/'EVALUATION_REGISTRATION.json')
    validate_matrix(contract,registration)
    template=read(base/'NATIVE_TEMPLATE.json');single=read(base/'ORIGINAL_SINGLE_SCOPE.json')
    if sha(base/'NATIVE_TEMPLATE.json') != contract['native_template_sha256'] or sha(base/'ORIGINAL_SINGLE_SCOPE.json') != contract['original_single_scope_sha256']:
        raise ValueError('Original native semantics or technical bound differs')
    if scope != make_scope(contract,registration,scope['case_id'],template,single,scope['source_files']):
        raise ValueError('Case scope differs from frozen complete matrix')
    if read(base/'STUDENT_BINDING.json')['model'] != contract['models'][scope['model_id']]:
        raise ValueError('Actual model binding differs from six-model freeze')
    verify_diagnostic(base, contract, scope['model_id'])
    if scope['phase']=='confirmation':
        seal=read(base/'CONFIRMATION_SEAL.json')
        if seal != dict(matrix_contract_id=contract['contract_id'],analysis_sha256=contract['analysis_sha256'],status='CONFIRMATION_ACCESS_ADMITTED'):
            raise ValueError('Separate confirmation access required')


def verify_diagnostic(base, contract, model_id):
    """Require exact persisted per-model offline16 bytes, never fabricate receipt."""
    from .model_diagnostics import CONTRACT_SHA
    ref=contract['offline16'][model_id]
    directory=Path(base)/'model_offline16'
    if sha(directory/'RESULT.json') != ref['result_sha256']:
        raise ValueError('Model offline16 result bytes differ')
    result=read(directory/'RESULT.json');model=contract['models'][model_id]
    if (result['status'],result['model_id'],result['model_sha256'],result['stats_sha256'],result['contract_sha256'],result['model_queries'],result['generated_H16_chunks']) != ('OFFLINE_TEACHER_PREFIX16_COMPLETE_NOT_CLOSED_LOOP_EVIDENCE',model_id,model['model_sha256'],model['shared_stats_sha256'],CONTRACT_SHA,16,16):
        raise ValueError('Exact model-level offline qualification required')
    for i in range(16):
        if sha(directory/('FRAME_'+str(i).zfill(2)+'_RESULT.json')) != result['row_sha256'][str(i)]:
            raise ValueError('Offline diagnostic row differs')
    from .diagnostic_evidence import verify_persistence
    verify_persistence(base,directory,ref)
