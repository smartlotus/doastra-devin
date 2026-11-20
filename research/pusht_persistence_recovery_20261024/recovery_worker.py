"""Prospective2750 failure-capsule continuation using unchanged ACT computation primitives."""
import argparse
import os
from pathlib import Path
import signal
import time
import uuid


def verify_import_bytes(checkpoint,obj,run,proof,sha):
    if (sha(checkpoint)!=proof['original_metadata_sha256']['FINAL_COMMITTED.json']
            or sha(obj)!=proof['original_checkpoint_sha256']
            or sha(run)!=proof['original_metadata_sha256']['RUN.json']):
        raise ValueError('Actual imported bytes differ from frozen import proof')


def run(root,run_dir,qualification,checkpoint,import_sha256):
    import torch
    from portable_unit import state,vendor_act as act,access_boundary
    from portable_unit.manifest import read,sha,verify,atomic
    from portable_unit.train_worker import construct,deployment_identity
    from portable_unit.formal_identity import contract,model_identity
    from portable_unit.dataset_adapter import validate_selection,check_stats
    from portable_unit.environment import qualify_environment,budget_check
    from portable_unit.recipe import validate_model_recipe
    from portable_unit.runtime_policy import require_no_user_cap,provider_identity,provider_deadline_seconds
    from portable_unit.checkpoint_store import validate,commit,capacity_check
    from portable_unit.provider_persistence import Publisher,provider_receipt_path,PersistenceUncertain

    root,run_dir=Path(root).resolve(),Path(run_dir).resolve();checkpoint=Path(checkpoint).resolve()
    manifest=verify(root)
    if manifest['status']!='BUDGET_FROZEN':raise ValueError('Original frozen deployment required')
    source={v['relative_path']:v['sha256'] for v in manifest['assets']}
    import portable_unit
    for path in Path(portable_unit.__file__).parent.glob('*.py'):
        if source.get('portable_unit/'+path.name)!=sha(path):raise ValueError('Original computation source differs')
    validate_selection(manifest,root);check_stats(root,manifest)
    frozen=contract(root,manifest);platform=qualify_environment(root,manifest)
    counts=validate_model_recipe(manifest['experiment'])
    budget_check(manifest['budget'],counts['model_count'],manifest['experiment']['updates_per_model'])
    require_no_user_cap(manifest['budget']);endpoint=provider_identity()
    imported=run_dir/'PERSISTENCE_FAILURE_IMPORT.json'
    if sha(imported)!=import_sha256:raise ValueError('Explicit original import proof differs')
    proof=read(imported);original=read(run_dir/'RUN.json')
    item=dict(id='96_7102',dose=96,seed=7102);identity=model_identity(frozen,item,platform)
    expected=dict(identity=identity,manifest_sha256=sha(root/'manifest.json'),item=item,
        training_contract_id=frozen['contract_id'],data_manifest_sha256=frozen['data_manifest_sha256'],mode_family='formal')
    if (original!=expected or proof['identity']!=identity or proof['step']!=2750
            or proof['status']!='FAILURE_CONTAINER_CAPSULE_IMPORTED_NOT_MODEL_RESTORED'
            or proof['synthetic_pause_written'] is not False
            or proof['original_provider_receipt_created'] is not False
            or proof['original_publication']!='UNKNOWN'
            or checkpoint.parent!=run_dir/'imported_checkpoint' or str(checkpoint)!=proof['checkpoint']):
        raise ValueError('Original run/import/checkpoint identity differs')
    for name in ('STATUS.json','TERMINAL.json','RECOVERY_START.json','OWNER.json','STOP'):
        if (run_dir/name).exists():raise FileExistsError('Recovery entry cannot replay or override existing control')
    receipt,obj=validate(checkpoint,identity)
    verify_import_bytes(checkpoint,obj,run_dir/'RUN.json',proof,sha)
    if receipt['step']!=2750 or receipt['platform']!=platform:raise ValueError('Exact original platform required')
    boundary=access_boundary.from_manifest(root,manifest);publisher=Publisher.from_manifest(root,manifest,boundary)
    try:from .fresh_qualification import verify_fresh
    except ImportError:from fresh_qualification import verify_fresh
    fresh=verify_fresh(Path(os.environ['DOASTRA_QUALIFICATION_BASE']),qualification,endpoint,
                       Path('/proc/sys/kernel/random/boot_id').read_text().strip())
    q=read(qualification)
    if (q['status']!='PASS' or q['deployment_identity']!=deployment_identity(manifest)
            or q['platform']!=platform or q['actual_optimizer_updates']!=3 or q['formal_optimizer_updates']!=0):
        raise ValueError('Fresh actual qualification for original deployment required')
    for key in ('zero_receipt','reference_receipt','replay_receipt'):
        publisher.verify_checkpoint(provider_receipt_path(q[key]),q[key])
    owner=dict(pid=os.getpid(),attempt=uuid.uuid4().hex,identity=identity,started_utc=time.time())
    atomic(run_dir/'OWNER.json',owner);attempt=run_dir/'attempts'/owner['attempt'];attempt.mkdir(parents=True)
    atomic(run_dir/'RECOVERY_START.json',dict(owner=owner,endpoint=endpoint,original=proof,
        qualification_sha256=sha(qualification),fresh_qualification=fresh,import_sha256=import_sha256,
        logical_start_step=2750,logical_final_step=5000,max_new_optimizer_updates=2250,
        original_compute_unknown=True,original_release_confirmed=False))
    step=2750;last_receipt=str(checkpoint);new_updates=0;paused=False;started=time.monotonic();prior_elapsed=receipt['elapsed']
    def emit(event,**extra):
        atomic(run_dir/'STATUS.json',dict(event=event,step=step,new_optimizer_updates=new_updates,
            original_unpersisted_compute='UNKNOWN',utc=time.time(),attempt=owner['attempt'],**extra),replace=True)
    def request_pause(*args):
        nonlocal paused
        paused=True
    previous=signal.signal(signal.SIGINT,request_pause)
    try:
        model,opt,sched,dataset,sampler=construct(root,manifest,7102,96)
        value=torch.load(obj,map_location='cpu',weights_only=False)
        if (value['step']!=2750 or value['sampled_windows']!=44000
                or value['precision']!='fp32' or value['scaler'] is not None):
            raise ValueError('Complete original optimizer boundary required')
        step=state.restore(value,model,opt,sched,sampler,identity,platform)
        del value
        emit('RESTORED_PERSISTENCE_FAILURE',sampled_windows=44000,checkpoint=last_receipt)
        def elapsed():return prior_elapsed+time.monotonic()-started
        first_update_proven=False
        def save_now():
            nonlocal last_receipt,first_update_proven
            local=attempt/('step_'+str(step)+'_'+uuid.uuid4().hex+'.pt')
            reserve=capacity_check(local.parent,run_dir,manifest['budget'])
            state.save(local,state.payload(step,model,opt,sched,sampler,identity,elapsed(),platform))
            if local.stat().st_size>reserve['reserve_bytes']:raise ValueError('Complete checkpoint exceeds reserve')
            saved=commit(local,run_dir/'checkpoints',dict(step=step,identity=identity,platform=platform,
                elapsed=elapsed(),initial_tensor_identity=receipt['initial_tensor_identity']),last_receipt)
            last_receipt=str(saved)
            provider=publisher.checkpoint(saved,run_dir/'RUN.json')
            local.unlink();publisher.offload_cache(run_dir/'checkpoints')
            emit('CHECKPOINT_COMMITTED',receipt=last_receipt,provider_receipt=str(provider),elapsed=elapsed())
            if step==2751 and not first_update_proven:
                atomic(run_dir/'FIRST_RECOVERED_UPDATE_PROVIDER_VERIFIED.json',
                    dict(step=step,new_optimizer_updates=new_updates,receipt=last_receipt,provider_receipt=str(provider),
                         original_unpersisted_compute='UNKNOWN',model_restored=True))
                first_update_proven=True
        last_save=time.monotonic()
        while step<5000:
            if new_updates>=2250:raise RuntimeError('Frozen2250 update bound reached')
            try:provider_deadline_seconds()
            except RuntimeError:paused=True
            if paused or (run_dir/'STOP').exists() or (boundary.base/'STOP').exists():
                save_now();emit('PAUSED',receipt=last_receipt,elapsed=elapsed());return
            try:metrics=access_boundary.update(boundary,act.update,model,opt,sched,dataset,sampler)
            except access_boundary.ScopedStop:
                paused=True;continue
            step+=1;new_updates+=1
            emit('WORK_COMMITTED',sampled_windows=step*16,metrics=metrics,elapsed=elapsed())
            if step==2751 or step%250==0 or time.monotonic()-last_save>=300:
                save_now();last_save=time.monotonic()
        result=dict(status='COMPLETE_FIXED_FINAL',step=5000,sampled_windows=80000,checkpoint=last_receipt,
            identity=identity,elapsed=elapsed(),training_contract_id=frozen['contract_id'],
            student_learning_claim=False,evaluation='NOT_RUN',new_optimizer_updates=new_updates,
            original_unpersisted_compute='UNKNOWN')
        atomic(run_dir/'TERMINAL.json',result);emit('COMPLETE_FIXED_FINAL',checkpoint=last_receipt)
    except PersistenceUncertain:
        emit('PERSISTENCE_UNKNOWN',last_committed_receipt=last_receipt);raise
    except BaseException as error:
        emit('FAILED',error_type=type(error).__name__,uncommitted_compute_unknown=True,last_committed_receipt=last_receipt);raise
    finally:
        signal.signal(signal.SIGINT,previous)
        if read(run_dir/'OWNER.json')==owner:(run_dir/'OWNER.json').unlink()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('root','run','qualification','checkpoint','import-sha256'):parser.add_argument('--'+name,required=True)
    args=parser.parse_args();run(args.root,args.run,args.qualification,args.checkpoint,args.import_sha256)
