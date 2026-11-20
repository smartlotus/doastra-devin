from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.action_effect import model
from research.baseline_stability.training import save_checkpoint,load_checkpoint,restore,seed_all
from research.angular_supervision.runtime import Budget,Paused,progress


def train(cfg,run,arm,request_stop_after=None):
    import torch
    run=Path(run)
    if arm not in cfg['arms']:raise ValueError('unknown arm')
    if request_stop_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('native injection only')
    budget=Budget(run,cfg['caps_hours']['training']);budget.tick();gpu=model.require_gpu();torch.set_num_threads(4)
    seed_all(cfg['seed'],torch)
    with np.load(cfg['dataset'],allow_pickle=False) as a:
        x=a['x'].copy();y=a['y'].copy();r=a['reset'].copy();keep=a['is_train'].astype(bool)
    with np.load(cfg['paired_dataset'],allow_pickle=False) as a:
        pk=a['is_train'].astype(bool);px=a['x'][pk].copy();py=a['y'][pk].copy();pr=a['reset'][pk].copy()
    groups=[np.flatnonzero(keep&(r==sid)) for sid in cfg['train_resets']]
    if any(len(g)==0 for g in groups) or len(px)!=32 or set(pr.tolist())!=set(cfg['train_resets']):raise ValueError('fixed training split changed')
    mean,scale=cfg['label_normalization']['mean'],cfg['label_normalization']['scale']
    net=model.build().to('cuda:0');opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    rng=np.random.default_rng(cfg['seed']);identity=f"{cfg['digest']}|{arm}|{cfg['seed']}";step=0
    if (run/'CHECKPOINT.json').exists():
        saved,_=load_checkpoint(run);step=restore(saved,net,opt,rng,identity,torch)
    else:
        p=save_checkpoint(run,net,opt,0,rng,identity,budget)
        common.write_json(run/'INITIAL_CHECKPOINT.json',p)
    try:
        while step<cfg['updates']:
            budget.tick();path=run/'UPDATE_ATTEMPTS.json';attempt=common.read_json(path)['attempted'] if path.exists() else 0
            if attempt>=cfg['max_attempted_updates']:raise Paused('fixed optimizer attempt allowance exhausted')
            common.write_json(path,{'attempted':attempt+1,'cap':cfg['max_attempted_updates']})
            idx=model.sample_indices(rng,groups,cfg['original_batch']);pair=rng.integers(len(px),size=cfg['pair_batch'])
            bx=np.concatenate([x[idx],px[pair].reshape(-1,278)]);by=np.concatenate([y[idx],py[pair].reshape(-1)])
            xt=torch.as_tensor(bx,device='cuda:0');yt=torch.as_tensor((by-mean)/scale,device='cuda:0');model.assert_cuda(net,xt,yt)
            opt.zero_grad(set_to_none=True);pred=net(xt).squeeze(-1)
            point=torch.nn.functional.smooth_l1_loss(pred,yt,beta=cfg['smooth_l1_beta'])
            pp=pred[cfg['original_batch']:].reshape(-1,2);target=yt[cfg['original_batch']:].reshape(-1,2)
            pairloss=torch.nn.functional.smooth_l1_loss(pp[:,1]-pp[:,0],target[:,1]-target[:,0],beta=cfg['smooth_l1_beta'])
            loss=point+(cfg['pair_coefficient']*pairloss if arm=='differential' else 0.)
            if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
            loss.backward();opt.step();step+=1
            if step%cfg['checkpoint_every']==0:
                save_checkpoint(run,net,opt,step,rng,identity,budget)
                progress(run,arm+' CUDA:0',updates=step,updates_done=step,updates_planned=cfg['updates'],gpu=gpu)
            if request_stop_after==step:
                save_checkpoint(run,net,opt,step,rng,identity,budget);common.write_json(run/'STOP',{'reason':'native checkpoint STOP'});budget.tick()
        save_checkpoint(run,net,opt,step,rng,identity,budget)
    except Paused:
        save_checkpoint(run,net,opt,step,rng,identity,budget);raise
    finally:budget.account()
    _,p=load_checkpoint(run)
    out={'status':'COMPLETE','contract_digest':cfg['digest'],'arm':arm,'updates':step,'endpoint_sha256':p['sha256'],
         'attempted_updates':common.read_json(run/'UPDATE_ATTEMPTS.json')['attempted'],'gpu':gpu}
    common.write_json(run/'RESULT.json',out);return out
