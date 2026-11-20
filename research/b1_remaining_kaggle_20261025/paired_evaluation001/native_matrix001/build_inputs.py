"""Build prospective deployment/job from real assets, never from test fixtures.

No provider calls or allocation. Root supplies actual runtime identity, current
exposure decisions and explicit finite seeds/budgets. Missing inputs fail closed.
"""
import argparse
from copy import deepcopy
from importlib import import_module
import os
from pathlib import Path
import shutil
from .contract import read,sha,digest,validate_matrix,verify_diagnostic,case_id
from .evaluation_job import validate_job,HISTORICAL
from .production_hooks import source_bindings
from .execution import immutable
from .deployment_binding import verify_deployment
from research.b1_cloud_eval_20261021.adapter import verify_package
from research.b1_formal30_20261024.runtime import verify_integration_sources
from research.pusht_formal_act_20261024.portable_unit.manifest import verify,inside


def assemble(original,source,index_path,provider_binding,destination):
    original=Path(original).resolve();source=Path(source).resolve();destination=Path(destination).resolve()
    outer=verify(original);index=read(index_path);provider=read(provider_binding)
    if (outer['contract_id']!=index['original_outer_contract_id'] or
            read(original/outer['cubeplace_contract'])['contract_id']!=index['original_data_contract_id'] or
            outer.get('fixture_only') is not False):
        raise ValueError('Exact original nonfixture data/source identities required')
    if set(provider)!={'task_id','owner_thread','complete_operation_seconds'}:
        raise ValueError('Actual B1 task/owner/complete-operation binding required')
    import math
    seconds=provider['complete_operation_seconds']
    if not provider['task_id'] or not provider['owner_thread'] or type(seconds) not in (int,float) or not math.isfinite(seconds) or seconds<=0:
        raise ValueError('Actual finite provider operation binding required')
    # Build the final source map before linking; never overwrite a hardlinked
    # original. Only new prospective source files replace their indexed version.
    files={row['relative_path']:inside(original,row['relative_path']) for row in outer['assets']
           if not row['relative_path'].startswith(('research/','cubeplace_unit/','portable_unit/'))}
    for relative,row in index['sources'].items():
        path=inside(source,relative)
        if path.stat().st_size!=row['size_bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Original source packet differs: '+relative)
        if relative in files:raise ValueError('Original source/data path collision')
        files[relative]=path
    names=set(source_bindings())|{
        'research.b1_formal30_20261024.persistence',
        'research.pusht_formal_act_20261024.portable_unit.checkpoint_store',
        'research.pusht_formal_act_20261024.portable_unit.manifest',
        'research.pusht_formal_eval_20261024.ledger','research.pusht_formal_eval_20261024.models',
        'research.pusht_formal_eval_20261024.design','research.pusht_act_pool_20261021.portable_unit.manifest',
        'research.b1_remaining_kaggle_20261025.paired_evaluation001.prepare',
        'research.b1_cloud_eval_20261021.adapter',__package__+'.build_inputs'}
    for name in list(names):
        for count in range(1,len(name.split('.'))):names.add('.'.join(name.split('.')[:count]))
    for name in sorted(names):
        module=import_module(name)
        if not getattr(module,'__file__',None):continue
        relative=name.replace('.','/')+('/__init__.py' if hasattr(module,'__path__') else '.py')
        files[relative]=Path(module.__file__).resolve()
    destination.mkdir(parents=True,exist_ok=False)
    for relative,path in sorted(files.items()):
        target=inside(destination,relative);target.parent.mkdir(parents=True,exist_ok=True)
        # Code is copied, so subsequent development cannot mutate a frozen view.
        if path.suffix=='.py':shutil.copyfile(path,target)
        else:
            try:os.link(path,target)
            except OSError:shutil.copyfile(path,target)
        if sha(target)!=sha(path):raise ValueError('Prospective copy differs')
    provenance=destination/'evaluation_provenance';provenance.mkdir()
    for path,name in ((original/'manifest.json','ORIGINAL_OUTER.json'),(Path(index_path),'SOURCE_INDEX.json'),
                      (Path(provider_binding),'PROVIDER_BINDING.json')):shutil.copyfile(path,provenance/name)
    current=deepcopy(outer);current.pop('contract_id')
    current['status']='EVALUATION_DEPLOYMENT_ASSEMBLED_NOT_JOB_ADMISSION'
    current['execution_scope']=dict(status='EVALUATION_ONLY_NO_OPTIMIZER_UPDATES',
        allowed_model_ids=sorted(f'dose{d}_seed{s}' for d in (30,120) for s in (886101,886102,886103)),optimizer_updates=0)
    current['runtime']['b1_integration_source_sha256']={k:sha(v) for k,v in files.items() if k.startswith('research/')}
    current['runtime']['b1_provider']=dict(provider,module_directory='b1_t1',source_sha256=index['t1_source_sha256'],
        namespace_path='b1_t1/NAMESPACE.json',namespace_sha256=sha(destination/'b1_t1/NAMESPACE.json'))
    current['evaluation_provenance']=dict(original_outer_contract_id=outer['contract_id'],source_index_sha256=sha(index_path),
        original_data_contract_id=index['original_data_contract_id'],production_sources=source_bindings())
    current['assets']=[dict(relative_path=p.relative_to(destination).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p))
                       for p in sorted(destination.rglob('*')) if p.is_file()]
    current['contract_id']=digest(current);immutable(destination/'manifest.json',current)
    verify(destination);verify_integration_sources(destination,current)
    return dict(contract_id=current['contract_id'],manifest_sha256=sha(destination/'manifest.json'),
                provider_calls=0,model_queries=0,status='REAL_DEPLOYMENT_ASSEMBLED_NOT_JOB_ADMISSION')


def freeze(spec_path,destination):
    """Spec paths name actual restored inputs; no inferred seed or exposure."""
    spec=read(spec_path);root=Path(spec['project_root']).resolve();destination=Path(destination).resolve()
    def path(value):
        item=Path(value);return item.resolve() if item.is_absolute() else (root/item).resolve()
    registration_path=path(spec['registration']);registration=read(registration_path)
    record=read(path(spec['model_inputs']));package=path(spec['deployment']);outer=verify(package)
    models={};checkpoints={};packages={}
    for model,row in record['models'].items():
        inference=path(row['package']);expected=row['expected']
        verify_package(inference,expected,package/'native_source/lab/src/manipulation_lab/env.py')
        actual_checkpoint=read(inference/'TRAINING_CONTRACT.json')['checkpoint_sha256']
        if row['checkpoint_sha256']!=actual_checkpoint:raise ValueError('Original checkpoint record differs')
        models[model]=expected;checkpoints[model]=actual_checkpoint;packages[model]=str(inference)
    from research.b1_remaining_kaggle_20261025.paired_evaluation001.prepare import matrix
    decisions=read(path(spec['exposures']));cases={}
    for row in matrix(registration):
        key=case_id(row['model_id'],row['root']);decision=decisions[key]
        cases[key]=dict(row,disposition=decision['disposition'],inference_seed=decision['inference_seed'],
                        exposure_evidence_sha256=sha(path(decision['evidence_file'])))
    if set(decisions)!=set(cases):raise ValueError('Exact360 exposure decisions required')
    historical=path(spec['historical_base']);restored=read(historical/'RESTORED.json')
    template=path(spec['native_template']);single=path(spec['single_scope'])
    native=package/'native_source'
    matrix_contract=dict(schema='doastra.b1.native_matrix.v1',status='FROZEN_ADMITTED_MATRIX',
        registration_contract_id=registration['contract_id'],cases=cases,models=models,checkpoint_sha256=checkpoints,
        native_source_files={p.relative_to(native).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
                             for p in sorted(native.rglob('*')) if p.is_file() and '__pycache__' not in p.parts},
        execution_deployment=dict(manifest_sha256=sha(package/'manifest.json'),contract_id=outer['contract_id']),
        analysis_sha256=sha(path(spec['analysis_file'])),native_template_sha256=sha(template),
        original_single_scope_sha256=sha(single),historical_cost_evidence_sha256=sha(path(spec['historical_cost_file'])),
        budget=spec['matrix_budget'],offline16={HISTORICAL:restored['reference']})
    matrix_contract['contract_id']=digest(matrix_contract);validate_matrix(matrix_contract,registration)
    verify_diagnostic(historical,matrix_contract,HISTORICAL)
    for expected in models.values():verify_deployment(package,matrix_contract,expected)
    from .model_diagnostics import inputs
    teacher=path(spec['teacher_contract']);teacher_root=path(spec['teacher_root']);inputs(teacher_root,teacher)
    runtime=spec['staging_runtime'];python=path(runtime['python']);exchange=path(runtime['exchange_config'])
    config=read(exchange)
    provider=outer['runtime']['b1_provider']
    if config['task_id']!=provider['task_id'] or config['owner_thread']!=provider['owner_thread']:
        raise ValueError('Actual runtime owner/task differs from prospective deployment')
    staging=dict(deployment=str(package),models=packages,teacher_contract=str(teacher),teacher_root=str(teacher_root),
        historical_base=str(historical),native_template=str(template),single_scope=str(single),python=str(python),
        python_sha256=sha(python),endpoint=config['endpoint'],exchange_config_sha256=sha(exchange),
        **{key:runtime[key] for key in ('max_small_archive_bytes','max_result_archive_bytes','min_free_bytes','termination_grace_seconds')})
    from . import diagnostic_worker,model_diagnostics
    # Serialize staging first in memory so a missing/invalid spec never writes a
    # FROZEN job. Exclusive files are written only after full validation.
    import json,hashlib
    staging_bytes=json.dumps(staging,indent=2,allow_nan=False).encode('utf8')
    job=dict(schema='doastra.b1.bounded_evaluation_job.v1',matrix_blueprint=matrix_contract,
        historical_reference=restored['reference'],phase='development',diagnostics=spec['diagnostics'],budget=spec['job_budget'],
        diagnostic_worker_sha256=sha(diagnostic_worker.__file__),diagnostic_source_sha256=sha(model_diagnostics.__file__),
        staging_sha256=hashlib.sha256(staging_bytes).hexdigest(),production_sources=source_bindings())
    job['job_id']=digest(job);validate_job(job,registration)
    destination.mkdir(parents=True,exist_ok=False)
    with (destination/'STAGING.json').open('xb') as stream:stream.write(staging_bytes)
    immutable(destination/'JOB.json',job);immutable(destination/'MATRIX_BLUEPRINT.json',matrix_contract)
    shutil.copyfile(registration_path,destination/'REGISTRATION.json')
    return dict(job_id=job['job_id'],provider_calls=0,model_queries=0,status='REAL_INPUT_JOB_FROZEN_NOT_EXECUTED')


if __name__=='__main__':
    parser=argparse.ArgumentParser();commands=parser.add_subparsers(dest='command',required=True)
    assembly=commands.add_parser('deployment')
    for key in ('original','source','index','provider-binding','destination'):assembly.add_argument('--'+key,required=True)
    job=commands.add_parser('job');job.add_argument('--spec',required=True);job.add_argument('--destination',required=True)
    args=parser.parse_args()
    print(assemble(args.original,args.source,args.index,args.provider_binding,args.destination) if args.command=='deployment'
          else freeze(args.spec,args.destination))
