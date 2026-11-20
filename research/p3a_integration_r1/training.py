"""Fixed-final ACT training; preserve full state at clean optimizer boundaries."""
import gc
import json
import os
from .io import write
from . import io, capsules
from research.matched_labeler.budget import read
from research.p3a_data_scale.data import Dataset,Sampler,base24_statistics,select_nested
from .ledger import StageClosed


def build_selection(rows):
    small,large=select_nested(rows)
    ds=Dataset(small,{})
    stats=base24_statistics(ds.arrays)
    return dict(small=small,large=large,stats=stats,selection_rule='First12/24qualifiedperconditionbyregisteredattemptorder',
        distribution='Success-selected from64attempts; not unconditional teacher reliability')


def checkpoint(b,key,step,policy,opt,sched,stream):
    from research.state_robust_visual_control_20261018 import recovery_runtime as rt
    folder=b.run/'models'/key;folder.mkdir(parents=True,exist_ok=True)
    current=folder/'CURRENT.json'
    if current.exists() and read(current)['step']==step:
        pointer=read(current)
        if rt.sha(pointer['path'])!=pointer['sha256']:raise ValueError('Existing same-step capsule drift')
        return pointer
    b.tick();b.storage(b.c['storage']['checkpoint_temp_bytes'])
    path=folder/('final.pt' if step==5000 else 'state_'+str(step).zfill(5)+'.pt')
    record=capsules.save_checkpoint(b.store,path,rt.payload(step,policy,opt,sched,stream,key,b.c['digest']),b.c['storage']['max_capsule_bytes'])
    if record['bytes']>b.c['storage']['max_capsule_bytes']:raise StageClosed('Actual fullcapsule exceeds frozen capacity bound')
    pointer=dict(path=str(path),**record);write(current,pointer,replace=True)
    # Only this run's complete, verified superseded recovery generations.
    files=sorted(folder.glob('state_*.pt'))
    keep=1 if step==5000 else 2
    for old in files[:-keep]:
        old.resolve().relative_to(b.run.resolve())
        receipt=read(old.with_suffix('.json'))
        b.store.remove(old,expected_sha256=receipt['sha256'])
        b.store.remove(old.with_suffix('.json'),expected_sha256=io.sha(old.with_suffix('.json')))
    b.tick(True);return pointer


def train_one(b,item,selection):
    import torch
    from research import short01_act_model_20261017 as act
    from research.state_robust_visual_control_20261018 import recovery_runtime as rt
    key=item['key'];folder=b.run/'models'/key
    if key in b.s['completed_models']:
        record=b.s['completed_models'][key]
        if rt.sha(record['path'])!=record['sha256']:raise ValueError('Completed endpoint changed')
        return
    b.require_clean_pause()
    if b.s['model_constructions']>=b.c['training_model_constructors']:raise StageClosed('Finite construction/resume cap')
    b.storage();b.reserve('construct:'+key,model_constructions=1)
    torch.set_num_threads(2);policy=act.make_model(item['seed']);b.commit()
    initial=act.tensor_digest(policy.state_dict());folder.mkdir(parents=True,exist_ok=True)
    init=folder/'INITIALIZATION.json'
    if init.exists():
        if read(init)['tensor_identity']!=initial:raise ValueError('Restored construction initial identity differs')
    else:write(init,dict(seed=item['seed'],tensor_identity=initial,size=item['size']))
    peer=b.run/'models'/((('48' if item['size']==24 else '24')+'_'+str(item['seed']))) /'INITIALIZATION.json'
    if peer.exists() and read(peer)['tensor_identity']!=initial:raise ValueError('Paired sizes have different stepzero')
    opt,sched=act.optimizer_and_scheduler(policy,updates=5000)
    rows=selection['small' if item['size']==24 else 'large'];dataset=Dataset(rows,selection['stats']);stream=Sampler(rows,item['seed'])
    step=0
    if (folder/'CURRENT.json').exists():
        cp=read(folder/'CURRENT.json');step=cp['step']
        if b.s['cursor']!=dict(key=key,step=step):raise RuntimeError('Exact clean checkpoint/cursor required')
        state=rt.restore(cp['path'],policy,opt,sched,stream,cp['sha256'],step)
        if state['key']!=key or state['contract_digest']!=b.c['digest']:raise ValueError('Capsule contract/model differs')
        del state
    b.s['cursor']=dict(key=key,step=step);b.persist()
    try:
        for step in range(step+1,5001):
            if b.stopping():
                checkpoint(b,key,step-1,policy,opt,sched,stream)
                b.require_clean_pause()
            if b.s['updates']>=20000 or b.s['sampled_windows']+16>320000:raise StageClosed('Fixed compute cap')
            b.reserve(key+':update:'+str(step),updates=1,sampled_windows=16)
            metrics=act.update(policy,opt,sched,dataset,stream,guard=b.tick)
            b.s['cursor']=dict(key=key,step=step)
            b.store.append(folder/'TRAINING.jsonl',dict(step=step,**metrics))
            b.commit()
            if step%250==0:checkpoint(b,key,step,policy,opt,sched,stream)
            if step%100==0:
                write(b.run/'heartbeat.json',dict(stage='training',model=key,step=step,models_complete=len(b.s['completed_models']),spent_s=b.s['spent_s']),replace=True)
                print(json.dumps(dict(model=key,step=step)),flush=True)
        final=read(folder/'CURRENT.json')
        if final['step']!=5000:raise ValueError('Missing fixed final endpoint')
        b.storage(210*1024**2)
        export=folder/'inference.pt'
        if export.exists():raise FileExistsError('Inference export already consumed')
        # This is an inference export; the full final capsule remains the recovery source.
        with b.store.atomic(export,210*1024**2) as out:
            torch.save(dict(model={k:v.detach().cpu() for k,v in policy.state_dict().items()},step=5000,key=key,contract_digest=b.c['digest'],stats=selection['stats']),out)
            out.flush();os.fsync(out.fileno())
        if export.stat().st_size>210*1024**2:raise StageClosed('Inference export capacity bound exceeded')
        decoded=torch.load(export,map_location='cpu',weights_only=False)
        if decoded['step']!=5000 or decoded['key']!=key or decoded['contract_digest']!=b.c['digest']:
            raise ValueError('Inference export metadata readback differs')
        if act.tensor_digest(decoded['model'])!=act.tensor_digest(policy.state_dict()):
            raise ValueError('Inference export tensor readback differs')
        write(folder/'INFERENCE_READBACK.json',dict(step=5000,key=key,bytes=export.stat().st_size,
            tensor_identity=act.tensor_digest(decoded['model']),contract_digest=b.c['digest']))
        exposure=stream.state()
        if sum(exposure['exposure'])!=80000 or sum(exposure['condition_exposure'])!=80000:raise ValueError('Final exposure is not5000x16')
        write(folder/'EXPOSURE.json',dict(rows=[dict(key=r['key'],root=r['root'],condition=r['condition'],count=n) for r,n in zip(rows,exposure['exposure'])],condition_exposure=exposure['condition_exposure']))
        result=dict(status='COMPLETE_FIXED_FINAL',step=5000,initial_tensor_identity=initial,parameters=sum(p.numel() for p in policy.parameters()),
            inference_path=str(export),inference_sha256=rt.sha(export),final=final,contract_digest=b.c['digest'])
        write(folder/'RESULT.json',result);b.s['completed_models'][key]=final;b.persist()
    finally:
        policy.cpu();del policy,opt,sched,dataset,stream;gc.collect();torch.cuda.empty_cache()


def train(c,b,selection):
    for item in c['model_order']:train_one(b,item,selection)
    if b.s['updates']!=20000 or b.s['sampled_windows']!=320000:raise ValueError('Incomplete fixed compute')
    # Shared condition RNG stream has identical exposure across both sizes.
    for seed in (7101,7102):
        a=read(b.run/'models'/('24_'+str(seed))/'EXPOSURE.json')['condition_exposure']
        z=read(b.run/'models'/('48_'+str(seed))/'EXPOSURE.json')['condition_exposure']
        if a!=z:raise ValueError('Paired condition exposure differs')
    write(b.run/'TRAINING_RESULT.json',dict(status='COMPLETE_FIXED_FINAL_FOUR_MODELS',contract_digest=c['digest'],endpoints=b.s['completed_models']))
