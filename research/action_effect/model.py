import numpy as np


def build():
    import torch
    return torch.nn.Sequential(torch.nn.Linear(278,128),torch.nn.LayerNorm(128),torch.nn.GELU(),
        torch.nn.Linear(128,128),torch.nn.LayerNorm(128),torch.nn.GELU(),torch.nn.Linear(128,1))


def require_gpu():
    import torch
    if not torch.cuda.is_available():raise ValueError('CUDA unavailable;no fallback')
    torch.cuda.set_device(0);name=torch.cuda.get_device_name(0)
    if 'RTX 5060' not in name:raise ValueError('NVIDIA RTX5060 required:'+name)
    return {'device':'cuda:0','name':name,'torch':torch.__version__,'cuda':torch.version.cuda}


def assert_cuda(model,*tensors):
    if any(p.device.type!='cuda' or p.device.index!=0 for p in model.parameters()):raise ValueError('predictor not on discrete CUDA:0')
    if any(t.device.type!='cuda' or t.device.index!=0 for t in tensors):raise ValueError('data tensor not on discrete CUDA:0')


def sample_indices(rng,groups,batch):
    chosen=rng.integers(len(groups),size=batch)
    return np.array([groups[g][rng.integers(len(groups[g]))] for g in chosen],dtype=np.int64)


def metrics(y,pred,resets):
    result={}
    for sid in sorted(set(resets.tolist())):
        keep=resets==sid;err=pred[keep]-y[keep]
        result[str(int(sid))]={'n':int(keep.sum()),'rmse':float(np.sqrt(np.mean(err**2))),'mae':float(np.mean(np.abs(err))),
                              'zero_rmse':float(np.sqrt(np.mean(y[keep]**2))),'zero_mae':float(np.mean(np.abs(y[keep])))}
    return {'per_reset':result,'macro_rmse':float(np.mean([v['rmse'] for v in result.values()])),
        'macro_mae':float(np.mean([v['mae'] for v in result.values()])),
        'zero_macro_rmse':float(np.mean([v['zero_rmse'] for v in result.values()])),
        'zero_macro_mae':float(np.mean([v['zero_mae'] for v in result.values()])),
        'micro_rmse':float(np.sqrt(np.mean((pred-y)**2))),'micro_mae':float(np.mean(np.abs(pred-y)))}


def reading(validation,heldout):
    delta=float(heldout[1]-heldout[0]);calibrated=validation['macro_rmse']<validation['zero_macro_rmse'];ranked=delta>=1e-3
    return {'reading':'offline_action_effect_signal' if calibrated and ranked else 'offline_action_effect_not_established',
        'validation_better_than_zero':bool(calibrated),'heldout_harm_ranked':bool(ranked),'heldout_corrected_minus_base':delta,
        'scope':'offline predictive development result;no unassisted rollout improvement,independent confirmation or novelty'}
