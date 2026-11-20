"""One bounded cloud preparation tree; never allocate or run scientific work."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from . import bounded,environment,expanded_archive
from .execute import sources as environment_sources

MOUNTS={'training_tree','native_archive','data_archive','descriptor','checkpoint','backbone'}


def sources(packet,plan_sha):
    environment_sources(packet,plan_sha)
    plan=environment.read(Path(packet)/'MX_ENVIRONMENT.json')
    for source in (Path(__file__),Path(expanded_archive.__file__)):
        ref=plan['files']['research/mx_kaggle_20261025/'+source.name]
        if environment.sha(source)!=ref['sha256']:raise ValueError('Executing cloud preparation source differs')
    layout=environment.read(Path(packet)/'MX_TRAINING_TAR_LAYOUT.json')
    if layout['archive']!=environment.ARCHIVES['training']:
        raise ValueError('Training TAR layout differs from original environment')


def copy_packet(packet,work,plan_sha):
    """Copy only sealed source/metadata; do not copy old runtime receipts/data."""
    sources(packet,plan_sha);package=work/'package';package.mkdir()
    plan=environment.read(packet/'MX_ENVIRONMENT.json')
    for name in plan['files']:
        destination=environment.inside(package,name);destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(environment.inside(packet,name),destination)
    shutil.copyfile(packet/'MX_ENVIRONMENT.json',package/'MX_ENVIRONMENT.json')
    environment.verify_packet(package,plan_sha)
    return package


def pipeline(packet,plan_sha,work,mounts,stop):
    """Called only inside the owned worker; all phases share its deadline."""
    if set(mounts)!=MOUNTS:raise ValueError('Exactly six explicit mounted input paths required')
    stop();package=copy_packet(Path(packet),Path(work),plan_sha)
    def phase(name):
        stop();bounded.record(work/('PHASE_'+name+'.json'),dict(phase=name,started_epoch=time.time()))
    phase('REBUILD_TRAINING')
    plan=environment.read(package/'MX_ENVIRONMENT.json');layout=package/'MX_TRAINING_TAR_LAYOUT.json'
    training=work/'original_training.tar'
    expanded_archive.rebuild(mounts['training_tree'],layout,
        plan['files']['MX_TRAINING_TAR_LAYOUT.json']['sha256'],training)
    phase('JOINT_ENVIRONMENT')
    def command(argv,log,env):
        stop();code=subprocess.run(argv,cwd=package,env=env,stdout=log,stderr=subprocess.STDOUT).returncode
        stop();return code
    restored=environment.restore(package,work,training,mounts['native_archive'],
        expected_plan_sha=plan_sha,command=command,stop=stop)
    phase('STAGE_DATA')
    contract=environment.read(package/'MX_CONTRACT.json')
    provider=environment.read(environment.inside(package,contract['data_provider']['path']))
    from research.pusht_act_pool_20261021.portable_unit.manifest import stage
    data=work/'dataset_stage'
    stage(mounts['data_archive'],provider['artifact']['sha256'],data,max_bytes=provider['artifact']['bytes'])
    phase('READ_ORIGINAL_INPUTS')
    env=dict(os.environ,**restored['child_environment'],PYTHONPATH=str(package))
    argv=[restored['python'],'-B','-m','research.mx_kaggle_20261025.mounted_inputs',
        '--packet',str(package),'--plan-sha',plan_sha,'--archive',mounts['data_archive'],
        '--descriptor',mounts['descriptor'],'--data-tree',str(data),'--checkpoint',mounts['checkpoint'],
        '--backbone',mounts['backbone']]
    with (work/'input_check.log').open('xb') as log:
        if command(argv,log,env)!=0:raise RuntimeError('Locked-runtime original input reader failed')
    stop();ready=environment.read(package/'MX_MOUNTED_READY.json')
    if (ready['status']!='MX_MOUNTED_INPUTS_READY_NO_MODEL_OR_NATIVE_EXECUTION'
            or ready['environment_plan_sha256']!=plan_sha or ready['contract_sha256']!=environment.CONTRACT_SHA):
        raise ValueError('Original input result identity differs')
    result=dict(status='MX_CLOUD_PREPARATION_READY_PREFIX_REQUIRED',environment_plan_sha256=plan_sha,
        environment=restored,inputs=ready,package=str(package),model_loads=0,optimizer_updates=0,
        native_calls=0,formal_execution_admitted=False,provider_release_verified=False)
    bounded.record(work/'PREPARED_INPUTS.json',result)
    return result


def worker(work):
    work=Path(work).resolve();cfg=environment.read(work/'CLOUD_PREPARE_CONFIG.json');control=work/'control'
    deadline=time.monotonic()+5
    while not (control/'OWNER.json').exists() and time.monotonic()<deadline:time.sleep(.05)
    owner=environment.read(control/'OWNER.json')
    if (sys.platform!='linux' or os.getsid(0)!=owner['pid'] or bounded.identity(owner['pid'])!=owner):
        raise ValueError('Cloud preparation requires its retained owned anchor')
    sources(Path(cfg['packet']),cfg['plan_sha'])
    def stop():
        if (work/'STOP').exists():raise RuntimeError('STOP during cloud preparation')
    pipeline(cfg['packet'],cfg['plan_sha'],work,cfg['mounts'],stop)


def execute(packet,plan_sha,work,mounts,*,seconds=1800):
    packet,work=Path(packet).resolve(),Path(work).resolve()
    sources(packet,plan_sha);environment.require_runtime()
    if set(mounts)!=MOUNTS:raise ValueError('Exactly six mounted inputs required')
    if type(seconds) is not int or not 0<seconds<=1800:raise ValueError('Preparation budget must be1..1800s')
    if work==packet or work in packet.parents or packet in work.parents:raise ValueError('Independent work directory required')
    paths={k:str(Path(v).resolve()) for k,v in mounts.items()}
    if not Path(paths['training_tree']).is_dir() or any(not Path(paths[k]).is_file() for k in MOUNTS-{'training_tree'}):
        raise ValueError('Required mounted original inputs missing')
    work.mkdir(parents=True,exist_ok=False)
    bounded.record(work/'CLOUD_PREPARE_CONFIG.json',dict(packet=str(packet),plan_sha=plan_sha,mounts=paths,seconds=seconds))
    env=dict(os.environ,**environment.CHILD_ENV,PYTHONPATH=str(packet))
    execution=bounded.run([sys.executable,'-B','-m','research.mx_kaggle_20261025.cloud_prepare','--worker',str(work)],
        work/'control',cwd=packet,env=env,seconds=seconds,grace=10,stop=work/'STOP')
    accepted=execution['status']=='PREPARATION_EXITED' and not (work/'STOP').exists()
    prepared=environment.read(work/'PREPARED_INPUTS.json') if accepted else None
    if accepted and (prepared['environment_plan_sha256']!=plan_sha
            or prepared['status']!='MX_CLOUD_PREPARATION_READY_PREFIX_REQUIRED'
            or prepared['package']!=str(work/'package')):raise ValueError('Preparation receipt differs')
    result=dict(status='MX_CLOUD_INPUTS_PREPARED' if accepted else 'MX_CLOUD_INPUTS_INCOMPLETE',
        execution=execution,prepared=prepared,provider_release_verified=False,formal_execution_admitted=False)
    bounded.record(work/'CLOUD_PREPARATION_FINAL.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--worker',help=argparse.SUPPRESS)
    p.add_argument('--packet');p.add_argument('--plan-sha');p.add_argument('--work');p.add_argument('--mounts-json')
    p.add_argument('--seconds',type=int,default=1800);a=p.parse_args()
    if a.worker:worker(a.worker);return 0
    if not all((a.packet,a.plan_sha,a.work,a.mounts_json)):p.error('packet, plan-sha, work and mounts-json required')
    result=execute(a.packet,a.plan_sha,a.work,environment.read(a.mounts_json),seconds=a.seconds)
    print(json.dumps(result,indent=2));return 0 if result['status']=='MX_CLOUD_INPUTS_PREPARED' else 2


if __name__=='__main__':raise SystemExit(main())
