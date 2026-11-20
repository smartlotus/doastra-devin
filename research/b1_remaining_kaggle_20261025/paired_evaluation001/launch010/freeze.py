"""Freeze a real prepared Linux VM's successor inputs without starting a job.

No environment provisioning, credentials, provider operations or JOB_STARTED.
The incompatible current whole job may be frozen for inspection only; its
prepare receipt explicitly refuses execution under the user's2400-second cap.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys

from ..job_prepare004 import block_job
from ..job_prepare004.entry_block import immutable, read, sha, verify_environment, verify_packet
from ..native_matrix001.contract import verify_diagnostic
from ..native_matrix001.deployment_binding import verify_deployment
from ..native_matrix001.evaluation_job import HISTORICAL
from ..native_matrix001.model_diagnostics import inputs as verify_teacher_inputs
from ..provider_persistence010.entry import source_bindings, verify_sources
from ..successor_scope010.scope import build_successor, verify_successor
from research.b1_cloud_eval_20261021.adapter import verify_package
from research.b1_formal30_20261024.runtime import verify_integration_sources
from research.pusht_formal_act_20261024.portable_unit.manifest import verify, inside
from .run_vm import budget_evidence


def public_exchange(config, provider):
    for value in (config, provider):
        if (value.get('provider_kind') in ('NONE', 'LOCAL_FILESYSTEM')
                or value.get('provider_persisted') is False or value.get('fixture_only') is True
                or value.get('deviation') == 'D5_LOCAL_RECEIPTS_ONLY'
                or value.get('execution_mode') in ('LOCAL_PROTOCOL_FIXTURE', 'OFFLINE_ADAPTER_FIXTURE')):
            raise ValueError('Actual provider binding required; local/fixture binding refused')
    endpoint = config.get('endpoint')
    if (not isinstance(endpoint, str) or not endpoint or endpoint.startswith('LOCAL:')
            or any(config.get(key) != provider.get(key) or not provider.get(key)
                   for key in ('task_id', 'owner_thread'))):
        raise ValueError('Actual endpoint/task/owner binding required')
    # Config must be public; no credential content belongs in frozen staging.
    if any(key.casefold() in ('access_token', 'refresh_token', 'client_secret', 'token', 'credentials')
           for key in config):
        raise ValueError('Public exchange configuration cannot contain credentials')
    return endpoint


def rebound_successor(parent_job, registration, terminal_receipt, deployment, *,
                      expected_manifest_sha256, staging_sha256, cost_evidence_sha256):
    deployment = Path(deployment).resolve()
    if sha(deployment / 'manifest.json') != expected_manifest_sha256:
        raise ValueError('Prospective execution manifest differs')
    outer = verify(deployment)
    if outer.get('fixture_only') is not False or not outer.get('evaluation_provenance', {}).get('provider_persistence010'):
        raise ValueError('Actual prospective provider010 deployment required')
    sources = source_bindings()
    verify_sources(deployment, outer, sources)
    verify_integration_sources(deployment, outer)
    child = build_successor(parent_job, registration, terminal_receipt,
        production_sources=sources, staging_sha256=staging_sha256,
        cost_evidence_sha256=cost_evidence_sha256)
    # build_successor intentionally carries the blueprint. Rebind execution to
    # the assembled bytes, retaining every model's original training identity.
    child = rebind_execution(child, registration, outer, expected_manifest_sha256)
    for model in child['matrix_blueprint']['models'].values():
        verify_deployment(deployment, child['matrix_blueprint'], model)
    return child, outer


def rebind_execution(child, registration, verified_outer, manifest_sha256):
    """Pure resealing step; callers must byte-verify outer before calling."""
    verify_successor(child, registration)
    value = deepcopy(child)
    matrix = value['matrix_blueprint']
    binding = dict(contract_id=verified_outer['contract_id'], manifest_sha256=manifest_sha256)
    if binding == matrix['execution_deployment']:
        raise ValueError('Old execution deployment cannot stand in for the source overlay')
    matrix['execution_deployment'] = binding
    matrix['contract_id'] = block_job.digest({k: v for k, v in matrix.items() if k != 'contract_id'})
    value['job_id'] = block_job.digest({k: v for k, v in value.items() if k != 'job_id'})
    verify_successor(value, registration)
    return value


def freeze_prepared_vm(packet, deployment, parent_job_path, registration_path, terminal_receipt,
                       exchange_config, cost_evidence, destination, *,
                       expected_index_sha256, expected_manifest_sha256, kernel_seconds=2400):
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 13):
        raise ValueError('Actual prepared Linux CPython3.13 VM required; no host path substitution')
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Fresh absent freeze directory required; no overwrite')
    packet = verify_packet(packet, expected_index_sha256)
    deployment = Path(deployment).resolve()
    for source in (packet, deployment):
        if destination.resolve() == source or source in destination.resolve().parents:
            raise ValueError('Freeze outputs cannot modify immutable inputs')
    parent, registration = read(parent_job_path), read(registration_path)
    config = read(exchange_config)
    python = Path(sys.executable).resolve()
    spec = read(packet / 'SPEC_PROSPECTIVE.json')
    if sha(registration_path) != sha(inside(packet, spec['registration'])):
        raise ValueError('Supplied registration must match the accepted packet bytes')
    inputs = {key: str(inside(packet, spec[key])) for key in
              ('native_template', 'single_scope', 'teacher_root', 'teacher_contract', 'historical_base')}
    rows = read(packet / 'MODEL_INPUTS.json')['models']
    if set(rows) != set(block_job.MODELS):
        raise ValueError('Exact six model input packages required')
    models = {key: str(inside(packet, rows[key]['package'])) for key in block_job.MODELS}
    outer = verify(deployment)
    endpoint = public_exchange(config, outer['runtime']['b1_provider'])
    staging = dict(python=str(python), python_sha256=sha(python), deployment=str(deployment),
        models=models, **inputs, **deepcopy(block_job.STAGING_LOCAL), endpoint=endpoint,
        exchange_config_sha256=sha(exchange_config))
    raw = json.dumps(staging, indent=2, allow_nan=False).encode('utf8')
    child, outer = rebound_successor(parent, registration, terminal_receipt, deployment,
        expected_manifest_sha256=expected_manifest_sha256,
        staging_sha256=hashlib.sha256(raw).hexdigest(), cost_evidence_sha256=sha(cost_evidence))
    matrix = child['matrix_blueprint']
    if (sha(inputs['native_template']) != matrix['native_template_sha256']
            or sha(inputs['single_scope']) != matrix['original_single_scope_sha256']):
        raise ValueError('Original native template/scope differs')
    verify_environment(outer, read(inputs['native_template']))
    for model_id in block_job.MODELS:
        inference = Path(models[model_id])
        verify_package(inference, matrix['models'][model_id],
                       deployment / 'native_source/lab/src/manipulation_lab/env.py')
        if read(inference / 'TRAINING_CONTRACT.json')['checkpoint_sha256'] != matrix['checkpoint_sha256'][model_id]:
            raise ValueError('Original checkpoint identity differs')
    verify_teacher_inputs(inputs['teacher_root'], inputs['teacher_contract'])
    verify_diagnostic(Path(inputs['historical_base']), matrix, HISTORICAL)
    evidence = budget_evidence(child, kernel_seconds=kernel_seconds)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(destination.parent).free < staging['min_free_bytes']:
        raise OSError('Unchanged prepared-VM2GiB storage floor unmet')
    if sha(exchange_config) != staging['exchange_config_sha256'] or sha(python) != staging['python_sha256']:
        raise ValueError('Actual VM input changed during freeze')
    destination.mkdir(exist_ok=False)
    immutable(destination / 'STAGING.json', staging)
    if sha(destination / 'STAGING.json') != child['staging_sha256']:
        raise ValueError('Frozen staging bytes differ')
    immutable(destination / 'JOB.json', child)
    immutable(destination / 'REGISTRATION.json', registration)
    receipt = dict(status='PREPARED_VM_INPUTS_FROZEN_NOT_LAUNCH_ADMISSION',
        job_id=child['job_id'], staging_sha256=child['staging_sha256'],
        execution_deployment=matrix['execution_deployment'], budget=evidence,
        preparation_sources={path.name: sha(path) for path in
                             (Path(__file__), Path(__file__).with_name('run_vm.py'))},
        provider_calls=0, credential_read=False, model_queries=0, job_started=False,
        execution_admissible=False)
    immutable(destination / 'PREPARE_RECEIPT.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'deployment', 'parent-job', 'registration', 'terminal-receipt',
                 'exchange-config', 'cost-evidence', 'destination', 'index-sha256', 'manifest-sha256'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze_prepared_vm(args.packet, args.deployment, args.parent_job,
        args.registration, args.terminal_receipt, args.exchange_config, args.cost_evidence,
        args.destination, expected_index_sha256=args.index_sha256,
        expected_manifest_sha256=args.manifest_sha256), sort_keys=True))
