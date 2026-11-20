"""Create a new B1 deployment from the verified original data and source-only packet."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import shutil
from research.pusht_formal_act_20261024.portable_unit.manifest import verify,read,sha,digest,inside,atomic

ORIGINAL_OUTER='89796c7ec0c9cc9fb867ce88ffe69536cbbb6d96a040729f1ca753dd572ac34b'
ORIGINAL_DATA='8074604ef944a0a8df586a41b199818d272830782254b213aeab84f61162d795'
OWNER='01a1697a-601b-7c50-bc59-0cda4d940adf'
MODEL='dose120_seed886101'
TASK='B1-NEXT-PAIRED120-20261024'
from research.b1_remaining_20261024.completed_prefix import scoped_order


def assemble(original,source,index_path,environment_path,specification,destination):
    original,source,destination=map(lambda p:Path(p).resolve(),(original,source,destination))
    outer=verify(original);index=read(index_path);environment=read(environment_path)
    if (outer['contract_id']!=ORIGINAL_OUTER or outer.get('fixture_only') is not False
            or index['original_outer_contract_id']!=ORIGINAL_OUTER
            or index['original_data_contract_id']!=ORIGINAL_DATA
            or read(original/outer['cubeplace_contract'])['contract_id']!=ORIGINAL_DATA):
        raise ValueError('Exact admitted B1 fresh120 original required')
    if (specification['allowed_model_ids']!=[MODEL] or specification['formal_updates']!=10000
            or specification['qualification_optimizer_calls']!=3 or specification['max_allocations']!=1
            or specification['replacement_allocations']!=0 or specification['development_roots']!=[]
            or specification['offline_root'] is not None or specification['offline_frames']!=[]):
        raise ValueError('Finite next-model training/export scope required; evaluation binds separately')
    if (outer['runtime']['versions']!=environment['versions']
            or outer['runtime']['lerobot_source_hashes']!=environment['lerobot_source_hashes']):
        raise ValueError('Original model implementation/environment differs')
    if environment['provider_ref']['sha256']!='2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f':
        raise ValueError('Existing training environment required')
    observations=specification['resource_observations']
    keys={'cu_available_observed','cu_per_hour_observed','seconds_per_update_observed','prep_io_qualification_hours'}
    if set(observations)!=keys:raise ValueError('Exact finite resource observation fields required')
    if any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in observations.values()) or observations['seconds_per_update_observed']<=0:
        raise ValueError('Actual nonnegative resource observations required')
    if not specification.get('resource_evidence'):raise ValueError('Resource estimate provenance required')
    for relative,row in index['sources'].items():
        p=inside(source,relative)
        if not p.is_file() or p.stat().st_size!=row['size_bytes'] or sha(p)!=row['sha256']:
            raise ValueError('Exact prospective source packet required')
    scope=dict(status='EXACT_MODEL_SCOPE_FROZEN',allowed_model_ids=[MODEL],
        external_completed_prefix=specification['external_completed_prefix'])
    for key in ('acceptance','archive','registration'):
        ref=scope['external_completed_prefix'][key]
        row=index['sources'].get(ref['path'])
        if row is None or row['size_bytes']!=ref['bytes'] or row['sha256']!=ref['sha256']:
            raise ValueError('Predecessor evidence must be included in frozen source index')
    scoped_order(source,{'execution_scope':scope},read(original/outer['cubeplace_contract']))
    # Never overwrite the old manifest, data or executing source files.
    destination.mkdir(parents=True,exist_ok=False)
    for row in outer['assets']:
        relative=row['relative_path']
        if relative.startswith(('cubeplace_unit/','portable_unit/')):continue
        target=inside(destination,relative);target.parent.mkdir(parents=True,exist_ok=True)
        os.link(inside(original,relative),target)
    for relative,row in index['sources'].items():
        target=inside(destination,relative);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise ValueError('Source overlay collides with immutable data')
        shutil.copyfile(inside(source,relative),target)
        if target.stat().st_size!=row['size_bytes'] or sha(target)!=row['sha256']:
            raise ValueError('Source changed during prospective deployment copy')
    provenance=destination/'deployment_provenance';provenance.mkdir()
    shutil.copyfile(original/'manifest.json',provenance/'ORIGINAL_OUTER.json')
    shutil.copyfile(index_path,provenance/'SOURCE_INDEX.json')
    shutil.copyfile(environment_path,provenance/'TRAINING_ENVIRONMENT_INPUT.json')
    atomic(provenance/'EXECUTION_SPECIFICATION.json',specification)
    current=deepcopy(outer);current.pop('contract_id')
    current.update(status='BUDGET_FROZEN',execution_scope=scope)
    current['budget'].update(observations)
    operation=max(current['budget']['max_interval_seconds'],current['budget']['max_cloud_lag_seconds'])
    current['runtime'].update(b1_integration_source_sha256=index['b1_integration_source_sha256'],
        b1_provider=dict(task_id=TASK,owner_thread=OWNER,
            module_directory='b1_t1',source_sha256=index['t1_source_sha256'],
            namespace_path='b1_t1/NAMESPACE.json',namespace_sha256=sha(source/'b1_t1/NAMESPACE.json'),
            complete_operation_seconds=operation))
    current['deployment_provenance']=dict(original_outer_contract_id=ORIGINAL_OUTER,
        original_data_contract_id=ORIGINAL_DATA,source_index_sha256=sha(index_path),
        environment_input_sha256=sha(environment_path),execution_specification_sha256=digest(specification),
        actual_GPU_qualification_required=True)
    current['assets']=[dict(relative_path=p.relative_to(destination).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p))
                       for p in sorted(destination.rglob('*')) if p.is_file()]
    current['contract_id']=digest(current);atomic(destination/'manifest.json',current)
    verify(destination);verify(original)
    scoped_order(destination,current,read(destination/current['cubeplace_contract']))
    if sha(original/'manifest.json')!=sha(provenance/'ORIGINAL_OUTER.json'):
        raise ValueError('Original manifest changed during assembly')
    return current
