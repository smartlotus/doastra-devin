"""Three fixed B1 child dispatches; serving and VM release remain separate stages."""
from pathlib import Path
import os
import subprocess
import sys
import time
from research.pusht_formal_act_20261024.portable_unit.manifest import read,atomic,verify
from research.b1_formal30_20261024.persistence import Checkpoints
from research.b1_formal30_20261024.runtime import create,prepare_child


class Stopped(RuntimeError):pass


def identity(pid):
    if os.name=='nt':
        import psutil
        return dict(pid=pid,creation_epoch=psutil.Process(pid).create_time())
    return dict(pid=pid,start_ticks=int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19]),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def dispatch(base,python,package,run,mode,*,model=None,checkpoint=None,qualification=None):
    base,package,run=map(Path,(base,package,run))
    if (base/'STOP').exists():raise Stopped('STOP before new child')
    argv=[str(python),'-B','-m','cubeplace_unit.worker','--root',str(package),'--run',str(run),'--mode',mode]
    for key,value in [('--model-id',model),('--checkpoint',checkpoint),('--qualification',qualification)]:
        if value is not None:argv.extend([key,str(value)])
    folder=base/'children'/(run.name+'_'+mode);folder.mkdir(parents=True,exist_ok=False)
    atomic(folder/'INTENT.json',dict(argv=argv,epoch=time.time()))
    env=dict(os.environ,PYTHONPATH=str(package),B1_EXCHANGE_BASE=str(base),CUBLAS_WORKSPACE_CONFIG=':4096:8',HF_HUB_OFFLINE='1')
    with (folder/'stdout.log').open('xb') as log:
        child=subprocess.Popen(argv,cwd=package,env=env,stdout=log,stderr=subprocess.STDOUT)
        owner={'pid':child.pid}
        try:
            owner=identity(child.pid);atomic(folder/'OWNER.json',owner)
            while True:
                if (base/'STOP').exists() and run.exists():(run/'STOP').touch(exist_ok=True)
                try:child.wait(timeout=15);break
                except subprocess.TimeoutExpired:
                    status=read(run/'STATUS.json') if (run/'STATUS.json').exists() else {'event':'STARTING'}
                    atomic(base/'STATE.json',dict(stage=mode,child=owner,worker_status=status,epoch=time.time()),replace=True)
        except BaseException:
            (base/'STOP').touch(exist_ok=True)
            if run.exists():(run/'STOP').touch(exist_ok=True)
            try:child.wait(timeout=300)
            except subprocess.TimeoutExpired:pass
            raise
        finally:
            if child.poll() is not None:
                log.flush();os.fsync(log.fileno());log.close()
                atomic(folder/'EXIT.json',dict(child=owner,exit_code=child.returncode,stdout_closed=True,epoch=time.time()))
    status=read(run/'STATUS.json') if (run/'STATUS.json').exists() else {}
    if child.returncode!=0:raise RuntimeError('B1 child failed; original evidence retained')
    if status.get('event') in ('PAUSED','PAUSED_INCOMPLETE_QUALIFICATION'):
        raise Stopped(status['event'])
    expected={'qualify-start':'QUALIFICATION_STAGE1_SAVED','qualify-resume':'QUALIFICATION_PASS','train':'MODEL_COMPLETE'}[mode]
    if status.get('event')!=expected:raise ValueError('B1 child has no expected clean completion')
    return owner


def train_next(base,python,package):
    """Must run on the assigned VM after original data/environment restore."""
    base,package=Path(base).resolve(),Path(package).resolve();outer=verify(package)
    if outer['execution_scope'].get('allowed_model_ids')!=['dose120_seed886101']:
        raise ValueError('Only the registered next paired120 model is admitted')
    contract=read(package/outer['cubeplace_contract'])
    from research.b1_remaining_20261024.completed_prefix import scoped_order
    scoped_order(package,outer,contract)
    qualification=base/'runs'/outer['qualification']['run_name']
    formal=base/'runs'/contract['experiment']['campaign_id']
    if qualification==formal:raise ValueError('Qualification must remain separate from formal training')
    _,boundary=create(package,outer)
    prepare_child(boundary)
    first=dispatch(base,python,package,qualification,'qualify-start')
    record=read(qualification/'QUALIFICATION_STAGE1.json')
    prepare_child(boundary)
    second=dispatch(base,python,package,qualification,'qualify-resume',checkpoint=record['split_receipt'])
    proof=read(qualification/'QUALIFICATION.json')
    if (first==second or not first.get('boot_id') or first.get('boot_id')!=second.get('boot_id')
            or proof.get('status')!='PASS' or proof.get('actual_optimizer_updates')!=3
            or proof.get('formal_optimizer_updates')!=0
            or any(proof.get(key,{}).get('pid')!=owner['pid'] or proof.get(key,{}).get('boot_id')!=owner['boot_id']
                   for key,owner in [('first_process',first),('restored_process',second)])):
        raise ValueError('Actual same-VM three-call qualification required')
    prepare_child(boundary)
    dispatch(base,python,package,formal,'train',model='dose120_seed886101',qualification=qualification/'QUALIFICATION.json')
    result=read(formal/'models/dose120_seed886101/RESULT.json')
    if result.get('status')!='COMPLETE_FIXED_FINAL' or result.get('step')!=10000 or result.get('sampled_windows')!=40000:
        raise ValueError('Exact fixed final10000 result required')
    receipt=Path(result['checkpoint']);receipt.resolve().relative_to(formal/'models/dose120_seed886101/checkpoints')
    namespace=read(package/outer['runtime']['b1_provider']['namespace_path'])
    provider=Checkpoints(None,namespace,None,dict(identity=result['identity'],run=read(formal/'RUN.json'))).require(receipt,formal/'RUN.json')
    if (provider.get('status')!='B1_FULL_STATE_PROVIDER_VERIFIED' or provider.get('step')!=10000
            or provider.get('identity')!=result['identity']):
        raise ValueError('Fixed final provider evidence differs')
    evidence=dict(status='NEXT_FORMAL10000_COMPLETE_EXPORT_PENDING',formal_optimizer_updates=10000,
        qualification_optimizer_updates=3,checkpoint=str(receipt),provider=provider,
        model_id='dose120_seed886101',historical_formal_updates_not_charged_here=10000,
        development_episodes=0,offline_diagnostic_frames=0,release_eligible=False)
    atomic(base/'TRAINING_RESULT.json',evidence)
    return evidence


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--base',required=True);parser.add_argument('--package',required=True)
    args=parser.parse_args()
    train_next(args.base,sys.executable,args.package)
