"""Cold eval preparation inside an already assigned VM; never allocates resources."""
from pathlib import Path
import argparse
import os
import sys
from research.pusht_formal_eval_20261024.ledger import read, durable_new
from research.pusht_formal_eval_20261024.models import sha
from research.pusht_formal_eval_20261024.run_worker import asset, validate


def prepare(base, plan, get, stop, restore_environment=None):
    base=Path(base).resolve()
    if plan.get('status')!='FROZEN_EVAL_BOOTSTRAP':raise ValueError('Frozen bootstrap required')
    config=read(asset(base,plan['config']))
    from .deployment import sources
    from .continuation import validate as validate_continuation
    sources(base,config)
    validate_continuation(base,read(asset(base,config['contract'])),read(asset(base,config['continuation'])))
    for name,expected in config['source_sha256'].items():
        path=(base/name).resolve();path.relative_to(base)
        if sha(path)!=expected:raise ValueError('Bootstrap deployment source differs')
    own=Path(__file__).resolve()
    if config['source_sha256'].get(own.relative_to(base).as_posix())!=sha(own):
        raise ValueError('Executing bootstrap must be sealed')
    paths={key:asset(base,plan[key]) for key in ('environment_metadata','environment_archive_metadata')}
    for key in ('training','runtime_manifest','contract','qualification','native_manifest'):
        asset(base,config[key])
    if set(config['models'])!={'24_7101','96_7101','24_7102','96_7102'}:
        raise ValueError('Four actual final models required before preparation')
    if set(plan['model_inputs'])!=set(config['models']):raise ValueError('Original model metadata set differs')
    for model_id,inputs in plan['model_inputs'].items():
        manifest=read(asset(base,inputs['model_manifest']));provider_path=asset(base,inputs['model_provider_ref'])
        if (manifest.get('model_id')!=model_id or manifest.get('status')!='FINAL_5000_PROVIDER_VERIFIED'
                or manifest.get('provider_ref_sha256')!=sha(provider_path)):
            raise ValueError('Original final model metadata differs')
        for key in ('model_manifest','model_provider_ref'):
            if any(inputs[key][k]!=config['models'][model_id][key][k] for k in ('bytes','sha256')):
                raise ValueError('Staged original metadata differs from deployment')
    for row in plan['downloads']:
        path=(base/row['asset']['path']).resolve();path.relative_to(base)
        if path.exists():raise FileExistsError('Bootstrap download target already exists')
        if any(row['provider'][k]!=row['asset'][k] for k in ('bytes','sha256')):
            raise ValueError('Download input binding differs')
    if restore_environment is None:
        from research.pusht_formal_eval_20261024.restore_environment import restore as restore_environment
    stop()
    with (base/'BOOTSTRAP.claim').open('x') as stream:stream.write(str(os.getpid()))
    python,receipt=restore_environment(base,plan['training_environment'],plan['native_environment'],
        read(paths['environment_metadata']),read(paths['environment_archive_metadata']),get,stop)
    for row in plan['downloads']:
        stop();path=(base/row['asset']['path']).resolve();path.relative_to(base)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():raise FileExistsError('Bootstrap download target already exists')
        if any(row['provider'][k]!=row['asset'][k] for k in ('bytes','sha256')):
            raise ValueError('Download input binding differs')
        get(row['provider'],path);asset(base,row['asset'])
    from research.pusht_formal_eval_20261024.restore_model import restore
    training=read(base/config['training']['path'])
    for model_id in ('24_7101','96_7101','24_7102','96_7102'):
        stop();bindings=config['models'][model_id];inputs=plan['model_inputs'][model_id]
        manifest=asset(base,inputs['model_manifest']);provider=asset(base,inputs['model_provider_ref'])
        directory=Path(bindings['model_manifest']['path']).parent
        shared={key:bindings[key]['path'] for key in ('data_manifest','config','backbone')}
        actual=restore(base,directory,manifest,provider,shared,training,model_id,get)
        if actual!=bindings:raise ValueError('Restored model differs from frozen deployment')
    validate(base,config);stop()
    durable_new(base/'BOOTSTRAP_READY.json',dict(status='COLD_INPUTS_VERIFIED_NOT_NATIVE_QUALIFIED',
        config_sha256=sha(base/'CONFIG.json'),python=str(python),model_constructions=0,native_calls=0))
    return Path(python)


def execute(base,plan_path):
    base=Path(base).resolve();plan_path=Path(plan_path).resolve();plan_path.relative_to(base)
    plan=read(plan_path);config=read(asset(base,plan['config']));job=read(base/'JOB_CONFIG.json')
    if (base/plan['config']['path']).resolve()!=base/'CONFIG.json':raise ValueError('Original CONFIG path required')
    runtime=read(asset(base,config['runtime_manifest']))
    os.environ.update(DOASTRA_ACCESS_FILE=str(base/'private/access.json'),
        DOASTRA_PROVIDER_PRIVATE=str(base/'private/provider'),DOASTRA_EXCHANGE_BASE=str(base),
        DOASTRA_PROVIDER_ENDPOINT=job['endpoint'],PYTHONPATH=str(base),PYTHONDONTWRITEBYTECODE='1')
    from research.pusht_formal_act_20261024.portable_unit.access_boundary import from_manifest,ScopedStop
    from research.pusht_formal_act_20261024.portable_unit.provider_persistence import Publisher
    boundary=from_manifest(base,runtime);publisher=Publisher.from_manifest(base,runtime,boundary)
    def stop():
        if (base/'STOP').exists():raise ScopedStop('STOP before cold preparation work')
    def get(ref,path):
        stop()
        from research.pusht_formal_eval_20261024.range_inputs import restore_input
        restore_input(ref,path,publisher.store.api,boundary)
        stop()
    python=prepare(base,plan,get,stop)
    if 'resume_prefix' in config:
        from research.act_eval_resume_20261024.preload import ensure
        from research.pusht_formal_act_20261024.portable_unit.access_boundary import complete_unit
        class RestoreReader:
            def verify_bytes(self,*args):
                stop()
                with complete_unit(boundary):return publisher.store.api.verify_bytes(*args)
        ensure(base,read(asset(base,config['resume_prefix'])),base/config['output']/'evaluation',
            read(asset(base,config['contract'])),read(asset(base,config['qualification'])),
            read(asset(base,config['continuation'])),RestoreReader())
        stop()
    from .deployment import bind
    bind(base)
    os.chdir(base)
    os.execv(str(python),[str(python),'-B','-m','research.act_eval_suffix_20261024.job_launcher','--base',str(base)])


def main(base,plan_path):
    base=Path(base).resolve()
    try:
        return execute(base,plan_path)
    except BaseException as error:
        from .cloud_job import CONTEXT_KEYS
        from research.pusht_formal_eval_20261024.process import identity
        job=read(base/'JOB_CONFIG.json')
        durable_new(base/'BOOTSTRAP_ERROR.json',dict(context={k:job[k] for k in CONTEXT_KEYS},
            bootstrap=identity(os.getpid()),status='BOOTSTRAP_FAILED_BEFORE_LAUNCHER',
            error_type=type(error).__name__,stop_requested=(base/'STOP').exists(),
            process_exit_verified=False))
        # Host must verify the originally captured process exit; this is not release evidence.
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True);parser.add_argument('--plan',required=True)
    args=parser.parse_args();main(args.base,args.plan)
