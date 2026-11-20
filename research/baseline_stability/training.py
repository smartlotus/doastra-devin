"""Seed before construction, restore the complete update state, keep cumulative budget."""
import os, random, time
from pathlib import Path
import numpy as np
from research.skill_recovery import common, teacher_feature_bridge as bridge
from research.f4_learning.dense_cache import load_pool
from research.p1_closeout.runtime import Budget, Paused

def seed_all(seed, torch):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def load_checkpoint(run):
    import torch
    run=Path(run); pointer=common.read_json(run/'CHECKPOINT.json')
    for slot in ('current','previous'):
        item=pointer.get(slot)
        if not item: continue
        path=run/item['file']
        if not path.exists() or common.sha256_file(path)!=item['sha256']: continue
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if saved['step']!=item['step']: raise ValueError('checkpoint step mismatch')
        return saved,item
    raise ValueError('no checksum-valid complete N8 checkpoint')

def save_checkpoint(run,head,opt,step,rng,identity,budget):
    import torch
    run=Path(run); run.mkdir(parents=True,exist_ok=True)
    pointer=run/'CHECKPOINT.json'; old=common.read_json(pointer) if pointer.exists() else {}
    path=run/'checkpoints'/f'update_{step:06d}_{time.time_ns()}.pt'; path.parent.mkdir(parents=True,exist_ok=True)
    payload={'schema':'n8-full-update-v1','step':step,'identity':identity,'head':head.state_dict(),
             'optimizer':opt.state_dict(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
             'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
             'sampler_rng':rng.bit_generator.state,'budget_spent_seconds':budget.state['spent_seconds']}
    temporary=path.with_suffix('.tmp'); torch.save(payload,temporary)
    check=torch.load(temporary,map_location='cpu',weights_only=False)
    if check['identity']!=identity or check['step']!=step: raise ValueError('checkpoint serialization failure')
    common.atomic_replace(temporary,path)
    item={'file':str(path.relative_to(run)),'sha256':common.sha256_file(path),'step':step}
    common.write_json(pointer,{'current':item,'previous':old.get('current')}); return item

def restore(saved,head,opt,rng,identity,torch):
    if saved['identity']!=identity: raise ValueError('N8 saved training identity drift')
    head.load_state_dict(saved['head']); opt.load_state_dict(saved['optimizer'])
    random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng']); torch.set_rng_state(saved['torch_rng'])
    if torch.cuda.is_available() and saved['cuda_rng']: torch.cuda.set_rng_state_all(saved['cuda_rng'])
    rng.bit_generator.state=saved['sampler_rng']; return saved['step']

def train(cfg,run,seed,update_progress,*,device='cuda',pool=None):
    import torch
    run=Path(run); run.mkdir(parents=True,exist_ok=True)
    budget=Budget(run,cfg['caps_hours']['train_each']); budget.tick()
    torch.set_num_threads(4); seed_all(seed,torch)
    material=load_pool(cfg['dense_cache'],'train') if pool is None else pool
    z=torch.as_tensor(material['z'],device=device); y=torch.as_tensor(material['labels'],device=device)
    if z.ndim!=3 or z.shape[1]!=6 or y.shape!=(len(z),6,6,2): raise ValueError('dense group shape')
    head=bridge.build_head(z.shape[-1],{'head':cfg['head']}).to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
    rng=np.random.default_rng(seed); identity=f"{cfg['digest']}|uniform_seeded|{seed}"; step=0
    if (run/'CHECKPOINT.json').exists():
        saved,_=load_checkpoint(run); step=restore(saved,head,opt,rng,identity,torch)
    try:
        budget.tick()
        while step<cfg['train']['updates']:
            budget.tick(); idx=rng.integers(len(z),size=cfg['train']['batch']); opt.zero_grad(set_to_none=True)
            prediction=head(z[idx].reshape(-1,z.shape[-1])).reshape(-1,6,6,2)
            loss=torch.nn.functional.smooth_l1_loss(prediction,y[idx],beta=cfg['train']['beta'])
            if not torch.isfinite(loss): raise ValueError('nonfinite supervised loss')
            loss.backward(); opt.step(); step+=1
            if step%cfg['train']['checkpoint_every']==0 or step==cfg['train']['updates']:
                save_checkpoint(run,head,opt,step,rng,identity,budget)
            update_progress(updates=step,updates_planned=cfg['train']['updates'],supervised_loss=float(loss.item()))
            budget.tick()
    except Paused:
        save_checkpoint(run,head,opt,step,rng,identity,budget); raise
    saved,item=load_checkpoint(run)
    if saved['step']!=cfg['train']['updates']: raise ValueError('N8 fixed endpoint incomplete')
    result={'status':'COMPLETE','seed':seed,'updates':step,'identity':identity,'feature_dim':z.shape[-1],
            'endpoint_sha256':item['sha256'],'initialization':'explicit seeded construction','contract_digest':cfg['digest']}
    common.write_json(run/'RESULT.json',result); return result
