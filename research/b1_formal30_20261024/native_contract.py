"""Bind the registered single development case to the actual first final export.

This prepares immutable local inputs, not exposure reconciliation or launch.
"""
from pathlib import Path
import json
from research.b1_cloud_eval_20261021.adapter import read,sha,verify_package


def make_scope(science,template,expected,checkpoint_sha256,source_files,worker_sha,audit_sha):
    import numpy as np
    delivery=science['student_delivery']
    if (science['model']['id'],delivery['root'],delivery['max_episodes'])!=('dose30_seed886101',941001,1):
        raise ValueError('Exact first-model single development scope required')
    item=expected['item']
    if (item['id'],item['dose'],item['seed'])!=('dose30_seed886101',30,886101) or expected['recipe']!=science['model']['architecture_reference']:
        raise ValueError('Registered model or recipe differs')
    if not checkpoint_sha256 or not expected['model_sha256'] or not expected['shared_stats_sha256']:
        raise ValueError('Actual model provenance required')
    rng=np.random.default_rng(941001)
    obj=np.array([.24,0.])+rng.uniform(-.008,.008,2)
    goal=np.array([.24,.065])+rng.uniform(-.008,.008,2)
    scope={k:template[k] for k in ('task_spec','qualification_caps','reset_caps','step_caps','required_native_packages')}
    scope.update(status='FROZEN_FIRST_FORMAL_STUDENT_ONE',root=941001,max_controls=240,
        model_sha256=expected['model_sha256'],stats_sha256=expected['shared_stats_sha256'],
        checkpoint_sha256=checkpoint_sha256,data_contract_id=expected['data_contract_id'],
        inference_contract_id=expected['inference_contract_id'],caps=delivery['caps'],
        technical_native_seconds_cap=delivery['technical_native_seconds_cap'],
        audit_seconds=delivery['audit_seconds'],pack_seconds=delivery['pack_seconds'],
        initial_object_xy=obj.tolist(),initial_goal_xy=goal.tolist(),inference_seed=1941001,
        inference_seed_basis='Prospective explicit choice under standing experiment authority; not a historical seed rule',
        source_files=source_files,worker_sha256=worker_sha,audit_sha256=audit_sha,
        exposure_reconciliation='REQUIRED_IN_OUTER_LIFECYCLE_BEFORE_OPEN',release_eligible=False)
    return scope


def prepare(base,science_path,template_path):
    base=Path(base).resolve();package=base/'deployment';source=package/'native_source';inference=base/'first_inference'
    targets=[base/'NATIVE_CONTRACT.json',base/'STUDENT_BINDING.json']
    if any(p.exists() for p in targets):raise FileExistsError('Immutable native binding already exists')
    outer=read(package/'manifest.json');training=read(inference/'TRAINING_CONTRACT.json');manifest=read(inference/'manifest.json')
    if training['outer_contract']!=outer['contract_id']:raise ValueError('Export belongs to another deployment')
    expected=dict(source_profile='FRESH_SAME_CLOUD120_MAX133',item=manifest['registered_model'],
        manifest_sha256=sha(inference/'manifest.json'),inference_contract_id=manifest['contract_id'],
        data_contract_id=training['data_contract'],outer_input_contract_id=outer['contract_id'],
        base30_fit_ids=training['normalization_fit_ids'],shared_stats_sha256=training['stats_sha256'],
        recipe=training['recipe'],model_sha256=sha(inference/'model.safetensors'))
    verify_package(inference,expected,source/'lab/src/manipulation_lab/env.py')
    files={p.relative_to(source).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
           for p in sorted(source.rglob('*')) if p.is_file()}
    required={'runtime_support.py','semantics.py','prefix.py','lab/src/manipulation_lab/env.py'}
    if not required<=files.keys():raise ValueError('Native source closure missing')
    from . import native_worker,native_audit
    scope=make_scope(read(science_path),read(template_path),expected,training['checkpoint_sha256'],
                     files,sha(native_worker.__file__),sha(native_audit.__file__))
    scope.update(scientific_scope_sha256=sha(science_path),native_template_sha256=sha(template_path))
    # Exclusive writes retain a partial binding on failure, never overwrite it.
    with targets[0].open('x',encoding='utf-8') as f:json.dump(scope,f,indent=2,allow_nan=False)
    binding=dict(contract_sha256=sha(targets[0]),model=expected,status='BOUND_NOT_EXPOSURE_RECONCILED',release_eligible=False)
    with targets[1].open('x',encoding='utf-8') as f:json.dump(binding,f,indent=2,allow_nan=False)
    return binding
