import numpy as np
from research.skill_recovery import common
from research.baseline_stability.training import load_checkpoint
from research.action_effect import model
from . import config


def reading(cfg,y,pred,resets):
    delta=np.asarray(y,dtype=np.float64)[:,1]-np.asarray(y,dtype=np.float64)[:,0]
    informative=np.abs(delta)>=cfg['informative_threshold'];metrics={}
    for arm,p in pred.items():
        p=np.asarray(p,dtype=np.float64);dp=p[:,1]-p[:,0]
        metrics[arm]={'pair_difference_rmse':float(np.sqrt(np.mean((dp-delta)**2))),
            'correct_informative_signs':int(np.sum((np.sign(dp)==np.sign(delta))&informative)),
            'predicted_differences':dp.tolist()}
    enough=int(informative.sum())>=cfg['min_informative'] and len(set(resets[informative].tolist()))>=cfg['min_informative_resets']
    a,b=metrics['pointwise'],metrics['differential']
    passed=enough and b['pair_difference_rmse']<a['pair_difference_rmse'] and b['correct_informative_signs']>a['correct_informative_signs']
    return {'reading':'offline_paired_difference_signal' if passed else 'offline_paired_difference_not_established',
        'informative_contexts':int(informative.sum()),'informative_resets':len(set(resets[informative].tolist())),
        'true_differences':delta.tolist(),'metrics':metrics,'sufficient_informative_contexts':bool(enough)}


def execute(cfg,run):
    import torch
    gpu=model.require_gpu();pred={};endpoints={};saved_arrays={};secondary={}
    with np.load(cfg['paired_dataset'],allow_pickle=False) as f:
        val=~f['is_train'].astype(bool);x=f['x'][val];y=f['y'][val];resets=f['reset'][val];actor=f['actor'][val];cells=f['cell_id'][val]
    with np.load(cfg['dataset'],allow_pickle=False) as f:
        val=~f['is_train'].astype(bool);ox=f['x'][val];oy=f['y'][val];orr=f['reset'][val]
    assert x.shape==(6,2,278) and set(resets.tolist())==set(cfg['validation_resets'])
    for arm in cfg['arms']:
        saved,p=load_checkpoint(run/arm)
        if saved['step']!=cfg['updates'] or saved['identity']!=f"{cfg['digest']}|{arm}|{cfg['seed']}":raise ValueError('endpoint mismatch')
        net=model.build().to('cuda:0');net.load_state_dict(saved['head']);net.eval();model.assert_cuda(net)
        def forward(xx):
            t=torch.as_tensor(xx,device='cuda:0');model.assert_cuda(net,t)
            with torch.inference_mode():out=net(t).squeeze(-1).cpu().numpy()*cfg['label_normalization']['scale']+cfg['label_normalization']['mean']
            if not np.isfinite(out).all():raise ValueError('nonfinite predictor output')
            return out
        pred[arm]=forward(x.reshape(-1,278)).reshape(6,2);original=forward(ox)
        secondary[arm]=model.metrics(oy,original,orr);endpoints[arm]=p['sha256']
        saved_arrays[arm+'_prediction']=pred[arm];saved_arrays[arm+'_original_prediction']=original
    path=config.REPORT/'PREDICTIONS.npz'
    common.atomic_npz(path,x=x,y=y,reset=resets,actor=actor,cell_id=cells,original_x=ox,original_y=oy,original_reset=orr,**saved_arrays)
    out={'status':'PASS','contract_digest':cfg['digest'],'gpu':gpu,'endpoint_sha256':endpoints,'reading':reading(cfg,y,pred,resets),
         'original_validation':secondary,'predictions_sha256':common.sha256_file(path),'scope':cfg['scope']}
    common.write_json(config.REPORT/'RESULT.json',out);return out
