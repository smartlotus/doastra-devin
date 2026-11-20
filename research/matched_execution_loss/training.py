import hashlib
from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as retained
from research.f4_learning.dense_cache import load_pool
from research.f4_learning.loss import losses
from research.p1_closeout.runtime import Budget,Paused

def parameter_digest(head):
    digest=hashlib.sha256()
    for name,value in sorted(head.state_dict().items()):
        a=value.detach().cpu().contiguous().numpy();digest.update(name.encode());digest.update(str(a.dtype).encode());digest.update(repr(a.shape).encode());digest.update(a.tobytes())
    return digest.hexdigest()

def build_matched_head(cfg,seed,device='cuda'):
    import torch
    retained.seed_all(seed,torch);control_reconstruction=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']})
    expected=parameter_digest(control_reconstruction);del control_reconstruction
    retained.seed_all(seed,torch);head=bridge.build_head(cfg['feature_dim'],{'head':cfg['head']}).to(device)
    actual=parameter_digest(head)
    if actual!=expected:raise ValueError('candidate initial parameters differ from seeded control reconstruction')
    return head,actual

def train(cfg,run,seed,callback,*,device='cuda',pool=None):
    import torch
    run=Path(run);run.mkdir(parents=True,exist_ok=True);budget=Budget(run,cfg['caps_hours']['train_each']);budget.tick()
    torch.set_num_threads(4)
    data=load_pool(cfg['dense_cache'],'train') if pool is None else pool
    z=torch.as_tensor(data['z'],device=device);y=torch.as_tensor(data['labels'],device=device)
    if z.shape[1:]!=(6,cfg['feature_dim']) or y.shape!=(len(z),6,6,2):raise ValueError('N11 dense group shape mismatch')
    head,initial_sha=build_matched_head(cfg,seed,device)
    opt=torch.optim.AdamW(head.parameters(),lr=cfg['train']['lr'],weight_decay=cfg['train']['weight_decay'])
    rng=np.random.default_rng(seed);identity=f"{cfg['digest']}|execution_aligned|{seed}";step=0
    if (run/'CHECKPOINT.json').exists():
        saved,_=retained.load_checkpoint(run);step=retained.restore(saved,head,opt,rng,identity,torch)
    try:
        budget.tick()
        while step<cfg['train']['updates']:
            budget.tick();indices=rng.integers(len(z),size=cfg['train']['batch']);opt.zero_grad(set_to_none=True)
            pred=head(z[indices].reshape(-1,z.shape[-1])).reshape(-1,6,6,2)
            value=losses(pred,y[indices],beta=cfg['train']['beta'],decay=cfg['train']['decay'],execution_lambda=cfg['train']['execution_lambda'])
            if not torch.isfinite(value['total']):raise ValueError('nonfinite N11 objective')
            value['total'].backward();opt.step();step+=1
            if step%cfg['train']['checkpoint_every']==0 or step==cfg['train']['updates']:retained.save_checkpoint(run,head,opt,step,rng,identity,budget)
            callback(updates=step,updates_planned=cfg['train']['updates'],total_loss=float(value['total'].item()),supervised_loss=float(value['supervised'].item()),execution_loss=float(value['execution'].item()))
            budget.tick()
    except Paused:
        retained.save_checkpoint(run,head,opt,step,rng,identity,budget);raise
    payload,pointer=retained.load_checkpoint(run)
    if payload['step']!=cfg['train']['updates']:raise ValueError('N11 fixed endpoint incomplete')
    result={'status':'COMPLETE','seed':seed,'arm':'execution_aligned','updates':step,'identity':identity,'feature_dim':cfg['feature_dim'],
            'endpoint_sha256':pointer['sha256'],'initial_parameters_sha256':initial_sha,'control_initial_match':'deterministic reconstruction of pinned seeded construction, not an archived original step-zero tensor',
            'execution_lambda':cfg['train']['execution_lambda'],'contract_digest':cfg['digest']}
    common.write_json(run/'RESULT.json',result);return result
