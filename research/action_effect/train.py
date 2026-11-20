import random
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.baseline_stability.training import save_checkpoint,load_checkpoint,restore,seed_all
from research.angular_supervision.runtime import Budget,Paused,progress
from . import config,model


def checkpoint(run,net,opt,step,rng,identity,budget):
    import torch
    run=Path(run);path=run/'checkpoints';path.mkdir(parents=True,exist_ok=True)
    # Reuse complete optimizer/RNG checkpoint format; identity pins this contract and dataset.
    return save_checkpoint(run,net,opt,step,rng,identity,budget)


def train(cfg,run,request_stop_after=None):
    import torch
    run=Path(run);budget=Budget(run,cfg['caps_hours']['training']);budget.tick()
    torch.set_num_threads(4);device=torch.device('cuda:0');gpu=model.require_gpu()
    seed_all(cfg['seed'],torch)
    material=np.load(cfg['dataset'],allow_pickle=False)
    x=material['x'].astype(np.float32);y=material['y'].astype(np.float32);r=material['reset'].astype(np.int64);train=material['is_train'].astype(bool)
    groups=[np.flatnonzero(train & (r==sid)) for sid in cfg['train_resets']]
    if any(len(g)==0 for g in groups):raise ValueError('empty grouped training reset')
    ymean,yscale=cfg['label_normalization']['mean'],cfg['label_normalization']['scale']
    net=model.build().to(device);opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    rng=np.random.default_rng(cfg['seed']);identity=f"{cfg['digest']}|action-effect|{cfg['seed']}";step=0
    if (run/'CHECKPOINT.json').exists():
        saved,_=load_checkpoint(run);step=restore(saved,net,opt,rng,identity,torch)
    else:checkpoint(run,net,opt,step,rng,identity,budget)
    model.assert_cuda(net)
    try:
        while step<cfg['updates']:
            budget.tick()
            attempt_path=run/'UPDATE_ATTEMPTS.json'
            attempts=common.read_json(attempt_path)['attempted'] if attempt_path.exists() else 0
            if attempts>=cfg['max_attempted_updates']:raise Paused('fixed optimizer-attempt cap exhausted;exact run retained')
            common.write_json(attempt_path,{'attempted':attempts+1,'cap':cfg['max_attempted_updates']})
            idx=model.sample_indices(rng,groups,cfg['batch'])
            xt=torch.as_tensor(x[idx],device=device);yt=torch.as_tensor((y[idx]-ymean)/yscale,device=device)
            model.assert_cuda(net,xt,yt);opt.zero_grad(set_to_none=True);pred=net(xt).squeeze(-1)
            loss=torch.nn.functional.smooth_l1_loss(pred,yt,beta=cfg['smooth_l1_beta'])
            if not torch.isfinite(loss):raise ValueError('nonfinite loss;previous full checkpoint retained')
            loss.backward();opt.step();step+=1
            if step%cfg['checkpoint_every']==0:
                checkpoint(run,net,opt,step,rng,identity,budget)
                progress(run,'action-effect CUDA:0 training',updates_done=step,updates_planned=cfg['updates'],gpu=gpu)
            if request_stop_after is not None and step==request_stop_after:
                checkpoint(run,net,opt,step,rng,identity,budget)
                common.write_json(run/'STOP',{'reason':'native committed optimizer checkpoint'});budget.tick()
        checkpoint(run,net,opt,step,rng,identity,budget)
    except Paused:
        checkpoint(run,net,opt,step,rng,identity,budget);raise
    finally:budget.account()
    _,pointer=load_checkpoint(run)
    common.write_json(run/'RESULT.json',{'status':'COMPLETE','contract_digest':cfg['digest'],'updates':step,'gpu':gpu,
        'attempted_updates':common.read_json(run/'UPDATE_ATTEMPTS.json')['attempted'],'endpoint_sha256':pointer['sha256']})
    return common.read_json(run/'RESULT.json')
