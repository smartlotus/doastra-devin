from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.baseline_stability.training import load_checkpoint
from . import config,model


def main():
    import torch
    cfg=config.load();config.validate(cfg);state=common.read_json(config.RUN/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(config.RUN):raise ValueError('released complete effect training required')
    gpu=model.require_gpu()
    material=np.load(cfg['dataset'],allow_pickle=False);x=material['x'];y=material['y'];r=material['reset'];val=~material['is_train'].astype(bool)
    saved,p=load_checkpoint(config.RUN)
    if saved['step']!=cfg['updates'] or saved['identity']!=f"{cfg['digest']}|action-effect|{cfg['seed']}":raise ValueError('endpoint identity/update mismatch')
    net=model.build().to('cuda:0');net.load_state_dict(saved['head']);net.eval();model.assert_cuda(net)
    with torch.inference_mode():pred=net(torch.as_tensor(x[val],device='cuda:0')).squeeze(-1).cpu().numpy()*cfg['label_normalization']['scale']+cfg['label_normalization']['mean']
    metrics=model.metrics(y[val],pred,r[val])
    held=np.load(cfg['heldout'],allow_pickle=False)
    with torch.inference_mode():hp=net(torch.as_tensor(held['x'],device='cuda:0')).squeeze(-1).cpu().numpy()*cfg['label_normalization']['scale']+cfg['label_normalization']['mean']
    reading=model.reading(metrics,hp)
    if not np.isfinite(pred).all() or not np.isfinite(hp).all():raise ValueError('nonfinite evaluation')
    prediction_path=config.REPORT/'PREDICTIONS.npz'
    common.atomic_npz(prediction_path,validation_indices=np.flatnonzero(val),
        validation_x=x[val],validation_y=y[val],validation_prediction=pred,
        validation_reset=r[val],validation_model=material['model'][val],
        validation_start=material['start'][val],validation_length=material['length'][val],
        validation_mask=material['mask'][val],heldout_x=held['x'],heldout_prediction=hp)
    out={'status':'PASS','contract_digest':cfg['digest'],'updates':saved['step'],'gpu':gpu,'validation':metrics,'heldout_predictions':hp.tolist(),'reading':reading,
         'endpoint_sha256':p['sha256'],'predictions_sha256':common.sha256_file(prediction_path),
         'scope':'offline predictor audit;no closed-loop rollout,actor update,teacher query or novelty claim'}
    common.write_json(config.REPORT/'RESULT.json',out);print(out);return out
