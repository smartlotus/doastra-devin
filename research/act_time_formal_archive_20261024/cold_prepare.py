"""Prepare formal36 assets and the existing joint environment; no native calls."""
from pathlib import Path
from research.act_time_20261021.formal_contract import read,file_sha,digest,validate
from research.pusht_formal_eval_20261024.ledger import durable_new
from research.pusht_formal_eval_20261024.restore_environment import restore as restore_environment
from .cold_assets import restore as restore_assets

EXECUTOR='01a1697a-601b-7c50-bc59-0cda4d940adf'
SCOPE='53d2b7bdfdfda6cea97cffb0b0b1ffb72474c051a310616d7c1ddd630deb3c4e'


def asset(root,ref):
    name=Path(ref['path'])
    if name.is_absolute() or '..' in name.parts:raise ValueError('Portable asset required')
    path=(root/name).resolve();path.relative_to(root)
    if path.stat().st_size!=ref['bytes'] or file_sha(path)!=ref['sha256']:
        raise ValueError('Frozen cold input changed')
    return path


def sources(root,plan):
    root=Path(root).resolve()
    if (plan.get('status')!='FROZEN_FORMAL36_COLD_INPUTS'
            or plan.get('execution_owner_thread')!=EXECUTOR):
        raise ValueError('Current executor cold plan required')
    own=Path(__file__).resolve().relative_to(root).as_posix()
    if plan['source_sha256'].get(own)!=file_sha(__file__):
        raise ValueError('Executing cold adapter must be sealed')
    for name,expected in plan['source_sha256'].items():
        path=(root/name).resolve();path.relative_to(root)
        if file_sha(path)!=expected:raise ValueError('Cold source closure differs')


def preflight(root,plan):
    root=Path(root).resolve();sources(root,plan)
    paths={k:asset(root,plan[k]) for k in ('contract','dataset_provider','environment_metadata','environment_archive_metadata')}
    contract=read(paths['contract'])
    if (digest(contract['scientific_scope'])!=SCOPE
            or plan.get('scientific_owner_thread')!=contract['owner_thread']
            or set(validate(contract,root,require_bound=False))!={'checkpoint','selection'}):
        raise ValueError('Original scientific scope and metadata-bound inputs required')
    return paths


def prepare(root,plan,api_factory,boundary,get,stop):
    root=Path(root).resolve();paths=preflight(root,plan)
    stop();durable_new(root/'COLD_PREPARATION_INTENT.json',dict(plan_sha256=digest(plan),
        execution_owner_thread=EXECUTOR,scientific_owner_thread=plan['scientific_owner_thread'],
        scientific_scope_sha256=SCOPE,optimizer_updates=0))
    python,environment=restore_environment(root,plan['training_environment'],plan['native_environment'],
        read(paths['environment_metadata']),read(paths['environment_archive_metadata']),get,stop)
    stop()
    assets=restore_assets(root,paths['contract'],read(paths['dataset_provider']),api_factory,boundary,get,stop)
    stop()
    result=dict(status='FORMAL36_COLD_INPUTS_READY_NATIVE_QUALIFICATION_REQUIRED',
        python=str(python),environment=environment,assets=assets,execution_owner_thread=EXECUTOR,
        scientific_owner_thread=plan['scientific_owner_thread'],scientific_scope_sha256=SCOPE,
        optimizer_updates=0,model_loads=0,native_calls=0)
    durable_new(root/'COLD_READY.json',result)
    return result
