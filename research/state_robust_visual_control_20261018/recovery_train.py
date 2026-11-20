"""Recovery of the saved FULL cursor; identical paired streams and inherited costs."""
import gc
import json
import os
import time

import psutil
import torch

from research import short01_act_model_20261017 as act
from research.skill_recovery import common
from research.deployment_efficiency.g05_train import admit_or_wait
from spatial.runtime import ProjectLock
from . import recovery_runtime as rt
from .source_dataset import SourceDataset


def checkpoint(budget, key, step, policy, opt, sched, stream):
    folder=budget.run/'models'/key
    budget.storage()
    path=folder/('final.pt' if step==5000 else f'state_{step:05d}.pt')
    rec=rt.save_checkpoint(path, rt.payload(step,policy,opt,sched,stream,key,budget.c['digest']))
    rt.atomic(folder/'CURRENT.json',dict(path=str(path),**rec))
    # Only two generations created by this recovery owner, including final.
    files=sorted(folder.glob('state_*.pt'))
    keep=1 if step==5000 else 2
    for old in files[:-keep]:
        assert old.parent==folder and old.name.startswith('state_')
        old.unlink();old.with_suffix('.json').unlink()
    budget.tick(True);return rec


def train_model(b, source, arm, seed):
    key=f'{source}__{arm}__{seed}';folder=b.run/'models'/key
    if key in b.s['completed']:
        result=rt.read(folder/'RESULT.json')
        if rt.sha(folder/'final.pt')!=result['final']['sha256']:raise ValueError('Final endpoint drift')
        return result
    if b.stopping():raise rt.Pause('STOP before constructing another model')
    b.storage();bundle=rt.read(rt.ROOT/b.c['source_bundles'][source]['path'])
    b.reserve(key+':construct',dict(constructors=1))
    torch.set_num_threads(2);policy=act.make_model(seed);b.commit()
    initial=act.tensor_digest(policy.state_dict());opt,sched=act.optimizer_and_scheduler(policy,updates=5000)
    train=SourceDataset(bundle,'train',arm);val=SourceDataset(bundle,'validation',arm)
    stream=rt.sampler([r['steps'] for r in train.rows],seed,arm)
    init=folder/'INITIALIZATION.json'
    if init.exists():
        if rt.read(init)['tensor_identity']!=initial:raise ValueError('Initialization changed')
    else:rt.atomic(init,dict(tensor_identity=initial,seed=seed,source=source,arm=arm))
    peer=b.run/'models'/f'{source}__{"MASK" if arm=="FULL" else "FULL"}__{seed}'/'INITIALIZATION.json'
    if peer.exists() and rt.read(peer)['tensor_identity']!=initial:raise ValueError('Paired initialization differs')
    step=0
    if (folder/'CURRENT.json').exists():
        pointer=rt.read(folder/'CURRENT.json')
        step=pointer['step']
        if b.s.get('cursor')!={'key':key,'step':step}:raise ValueError('Resume cursor differs from checkpoint')
        state=rt.restore(pointer['path'],policy,opt,sched,stream,pointer['sha256'],step)
        del state
    elif key==b.c['inherit_checkpoint']['key']:
        cp=b.c['inherit_checkpoint'];step=cp['step']
        if initial!=cp['initial_tensor_identity']:raise ValueError('Inherited FULL initial tensor identity differs')
        state=rt.restore(rt.ROOT/cp['path'],policy,opt,sched,stream,cp['sha256'],step);del state
        rt.atomic(folder/'INHERITED.json',cp)
    b.s['cursor']={'key':key,'step':step};b.persist()
    for update in range(step+1,5001):
        if b.stopping():
            if not (folder/'CURRENT.json').exists() or rt.read(folder/'CURRENT.json')['step']!=update-1:
                checkpoint(b,key,update-1,policy,opt,sched,stream)
            raise rt.Pause('Saved at completed optimizer boundary')
        b.reserve(f'{key}:update{update}',dict(updates=1,sampled_windows=16))
        metrics=act.update(policy,opt,sched,train,stream,guard=b.tick)
        b.s['cursor']={'key':key,'step':update}
        with (folder/'TRAINING.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(step=update,sampler_state_sha256=rt.fingerprint(stream.state()),**metrics))+'\n')
        b.commit()
        if update%1000==0:
            b.reserve(f'{key}:validation{update}',dict(diagnostic_windows=sum(r['steps'] for r in val.rows)))
            result=act.validation(policy,val,guard=b.tick)
            rt.atomic(folder/f'VALIDATION_{update:05d}.json',result);b.commit()
        if update%500==0:checkpoint(b,key,update,policy,opt,sched,stream)
        if update%100==0:
            rt.atomic(b.run/'heartbeat.json',dict(stage='training',case_key=key,updates=update,
                      updated_utc=common.now_utc(),contract_digest=b.c['digest']))
            print(json.dumps(dict(model=key,step=update,spent_s=b.s['spent_s'])),flush=True)
    final=rt.read(folder/'CURRENT.json')
    if final['step']!=5000:raise ValueError('Missing fixed5000 endpoint')
    result=dict(status='COMPLETE_FIXED_ENDPOINT',key=key,initial_tensor_identity=initial,
                final=final,parameters=sum(p.numel() for p in policy.parameters()),
                contract_digest=b.c['digest'],step=5000)
    rt.atomic(folder/'RESULT.json',result);b.s['completed'][key]=final;b.persist()
    policy.cpu();del policy,opt,sched,train,val,stream;gc.collect();torch.cuda.empty_cache()
    return result


def run(resume=False):
    c=rt.load_contract();b=rt.Budget(c)
    if b.path.exists():
        rt.validate_entry(b.s,resume)
    elif resume:raise RuntimeError('Nothing to resume')
    if (rt.ROOT/'STOP').exists():raise RuntimeError('Project STOP remains in effect')
    if resume and (rt.RUN/'STOP').exists():(rt.RUN/'STOP').unlink()
    with ProjectLock(rt.RUN):
        admission=admit_or_wait(0)
        telemetry=admission.get('telemetry',{})
        if admission.get('admission')!='capacity_available' or telemetry.get('free_memory_bytes',0)<6000*1024**2:
            raise RuntimeError('Reliable6000MiBheadroomrequired;noexistingworkerinterference')
        rt.RUN.mkdir(exist_ok=True,parents=True)
        rt.atomic(rt.RUN/'ADMISSION.json',admission)
        process=psutil.Process();owner=dict(pid=process.pid,created=process.create_time(),run=str(rt.RUN))
        rt.atomic(rt.RUN/'owner.json',owner);b.s['status']='RUNNING';b.s['session_open']=owner;b.persist()
        try:
            b.enter('training')
            for source in c['sources']:
                for seed in c['seeds']:
                    for arm in ('FULL','MASK'):train_model(b,source,arm,seed)
            b.tick(True);b.s['status']='TRAINING_COMPLETE';b.s['session_open']=None;b.persist()
            rt.atomic(rt.RUN/'TRAINING_RESULT.json',dict(status='TRAINING_COMPLETE',contract_digest=c['digest'],endpoints=b.s['completed']))
        except BaseException as exc:
            b.s['status']='PAUSED' if isinstance(exc,rt.Pause) else 'INCOMPLETE'
            b.s['error']=repr(exc);b.s['session_open']=None
            now=time.monotonic();b.s['spent_s'][b.stage]+=max(0,now-b.anchor);b.persist()
            rt.atomic(rt.RUN/'ERROR.json',dict(status=b.s['status'],error=repr(exc),contract_digest=c['digest']))
            if not isinstance(exc,rt.Pause):raise
        finally:
            if (rt.RUN/'owner.json').exists() and rt.read(rt.RUN/'owner.json')==owner:(rt.RUN/'owner.json').unlink()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','resume']);a=p.parse_args()
    run(a.action=='resume')
