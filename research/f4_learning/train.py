"""Two fixed-seed F4 arms with complete update checkpoints."""
from pathlib import Path
import os,random,time
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.p1_closeout.runtime import Budget,Paused,progress
from .loss import losses
from .dense_cache import load_pool


def save(run,head,optimizer,step,rng,identity):
    import torch
    run=Path(run);path=run/'CHECKPOINT.json';old=common.read_json(path) if path.exists() else None
    file=run/'checkpoints'/f'step_{step:06d}_{time.time_ns()}.pt';file.parent.mkdir(parents=True,exist_ok=True)
    payload={'schema':'f4-head-checkpoint-v1','step':step,'identity':identity,'head':head.state_dict(),
             'optimizer':optimizer.state_dict(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
             'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
             'sampler_rng':rng.bit_generator.state}
    tmp=file.with_suffix('.tmp');torch.save(payload,tmp);torch.load(tmp,map_location='cpu',weights_only=False);os.replace(tmp,file)
    current={'file':str(file.relative_to(run)),'sha256':common.sha256_file(file),'step':step}
    common.write_json(path,{'current':current,'previous':old['current'] if old else None})
    return path


def train(cfg,run,seed,arm,*,device='cuda'):
    import torch
    run=Path(run);identity=cfg['digest']+'|'+str(seed)+'|'+arm
    pool=load_pool(cfg['dense_cache'], 'train');z=torch.from_numpy(pool['z']).to(device);y=torch.from_numpy(pool['labels']).to(device)
    head=bridge.build_head(int(z.shape[-1]),cfg['fte_bridge']).to(device);optimizer=torch.optim.AdamW(head.parameters(),lr=cfg['train']['head_lr'])
    rng=np.random.default_rng(seed);step=0
    identity=cfg['digest']+'|'+str(seed)+'|'+arm
    pointer=run/'CHECKPOINT.json'
    if pointer.exists():
        current=common.read_json(pointer)['current']; payload=torch.load(run/current['file'],map_location=device,weights_only=False)
        if payload.get('identity')!=identity: raise ValueError('F4 checkpoint identity drift')
        if common.sha256_file(run/current['file'])!=current['sha256']: raise ValueError('F4 checkpoint hash drift')
        head.load_state_dict(payload['head']); optimizer.load_state_dict(payload['optimizer']); step=int(payload['step'])
        random.setstate(payload['python_rng']); np.random.set_state(payload['numpy_rng']); torch.set_rng_state(payload['torch_rng'])
        if torch.cuda.is_available() and payload['cuda_rng']: torch.cuda.set_rng_state_all(payload['cuda_rng'])
        rng.bit_generator.state=payload['sampler_rng']
    budget=Budget(run,cfg['caps']['train_hours'])
    try:
        while step<cfg['train']['updates']:
            budget.tick();idx=rng.integers(len(z),size=cfg['train']['batch'])
            optimizer.zero_grad(set_to_none=True)
            pred=head(z[idx].reshape(-1,z.shape[-1])).reshape(-1,6,6,2)
            value=losses(pred,y[idx],beta=cfg['train']['beta'],decay=cfg['train']['decay'],
                         execution_lambda=cfg['train']['execution_lambda'] if arm=='execution_aligned' else 0.)
            if not torch.isfinite(value['total']):raise ValueError('nonfinite F4 loss')
            value['total'].backward();optimizer.step();step+=1
            if step%cfg['train']['checkpoint_every']==0 or step==cfg['train']['updates']:save(run,head,optimizer,step,rng,identity)
            progress(run,f'F4 {arm} seed{seed}',updates=step,updates_planned=cfg['train']['updates'],loss=float(value['total'].item()))
            progress(run.parents[1],f'F4 {arm} seed{seed}',current_run=str(run),updates=step,
                     updates_planned=cfg['train']['updates'],loss=float(value['total'].item()))
            budget.tick()
    except Paused:
        save(run,head,optimizer,step,rng,identity);return None
    common.write_json(run/'RESULT.json',{'status':'COMPLETE','seed':seed,'arm':arm,'updates':step,
                   'execution_lambda':cfg['train']['execution_lambda'] if arm=='execution_aligned' else 0.,
                   'checkpoint_sha256':common.read_json(run/'CHECKPOINT.json')['current']['sha256'],
                   'contract_digest':cfg['digest'],'selection':'fixed endpoint'})
    return common.read_json(run/'RESULT.json')
