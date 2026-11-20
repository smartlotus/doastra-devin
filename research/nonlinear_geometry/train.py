import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.action_effect.model import require_gpu,assert_cuda,sample_indices
from research.baseline_stability.training import save_checkpoint,load_checkpoint,restore,seed_all
from research.angular_supervision.runtime import Budget,Paused,progress
from . import data,model

def fit(cfg,run,request_stop_after=None):
    import torch
    run=Path(run)
    if request_stop_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('native pause injection only')
    data.validate(cfg['material']);budget=Budget(run,1);budget.tick();gpu=require_gpu();torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;seed_all(cfg['seed'],torch)
    with np.load(cfg['material']['dataset'],allow_pickle=False) as a:
        x=a['x'];y=a['y'];ids=a['reset'];keep=a['is_train'].astype(bool);xm=a['x_mean'];xs=a['x_std'];ym=a['y_mean'];ys=a['y_std']
    xt=torch.as_tensor(((x-xm)/xs).astype(np.float32),device='cuda:0');yt=torch.as_tensor(((y-ym)/ys).astype(np.float32),device='cuda:0')
    groups=[np.flatnonzero(keep&(ids==s)) for s in cfg['material']['train_resets']]
    net=model.build().to('cuda:0');opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=0);assert_cuda(net,xt,yt)
    rng=np.random.default_rng(cfg['seed']);identity=cfg['digest'];step=0
    if (run/'CHECKPOINT.json').exists():saved,_=load_checkpoint(run);step=restore(saved,net,opt,rng,identity,torch)
    else:common.write_json(run/'INITIAL_CHECKPOINT.json',save_checkpoint(run,net,opt,0,rng,identity,budget))
    try:
        while step<cfg['updates']:
            budget.tick();p=run/'UPDATE_ATTEMPTS.json';attempt=common.read_json(p)['attempted'] if p.exists() else 0
            if attempt>=cfg['max_attempted_updates']:raise Paused('fixed attempted-update allowance exhausted')
            common.write_json(p,{'attempted':attempt+1,'cap':cfg['max_attempted_updates']})
            idx=torch.as_tensor(sample_indices(rng,groups,cfg['batch']),device='cuda:0');opt.zero_grad(set_to_none=True)
            loss=torch.nn.functional.mse_loss(net(xt[idx]),yt[idx])
            if not torch.isfinite(loss):raise ValueError('nonfinite probe loss')
            loss.backward();opt.step();step+=1
            if step%cfg['checkpoint_every']==0 or step==cfg['updates']:
                save_checkpoint(run,net,opt,step,rng,identity,budget);progress(run,'nonlinear geometry CUDA:0',updates=step,updates_done=step,updates_planned=cfg['updates'],loss=float(loss.item()),gpu=gpu)
            if step==request_stop_after:common.write_json(run/'STOP',{'reason':'native optimizer boundary pause'});budget.tick()
        save_checkpoint(run,net,opt,step,rng,identity,budget)
    except Paused:save_checkpoint(run,net,opt,step,rng,identity,budget);raise
    finally:budget.account()
    net.eval()
    with torch.no_grad():pred=np.concatenate([net(chunk).cpu().numpy() for chunk in xt.split(512)]).astype(np.float64)*ys+ym
    validation=model.metrics(y[~keep],pred[~keep],ids[~keep]);training=model.metrics(y[keep],pred[keep],ids[keep])
    value=validation['macro']['yaw_sincos_rmse'];baseline=cfg['material']['baseline_macro']
    reading='nonlinear_yaw_access_signal' if value<baseline['ridge']['yaw_sincos_rmse'] and value<baseline['constant_training_baseline']['yaw_sincos_rmse'] else 'nonlinear_yaw_access_unresolved'
    common.atomic_npz(run/'PREDICTIONS.npz',prediction=pred,true=y,reset=ids,is_train=keep)
    result={'status':'COMPLETE','contract_digest':cfg['digest'],'updates':step,'attempted_updates':common.read_json(run/'UPDATE_ATTEMPTS.json')['attempted'],'gpu':gpu,'training':training,'validation':validation,'linear_baseline':baseline,'reading':reading,'endpoint':load_checkpoint(run)[1],'new_actor_updates':0,'new_rollouts':0,'new_teacher_queries':0,'scope':'one fixed nonlinear readout on inspected groups;not a policy improvement,independent confirmation or information absence proof'}
    common.write_json(run/'RESULT.json',result);return result
