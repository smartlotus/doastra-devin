"""Compile genuine recovery residuals; no optimizer update or simulation."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability.training import load_checkpoint
from research.angular_supervision.training import feature_pool
from . import config
from .model import Patch


def main():
    import torch
    torch.set_num_threads(4)
    if (config.REPORT/'PATCH_BANK.npz').exists():raise ValueError('compiled support retained; inspect rather than replace')
    old,_=bridge.load_cache(config.ROOT/'runs/fte_bridge_20261007')
    original=old['train']['z'];coupled=feature_pool(config.ROOT/'runs/coupled_learning_20261012/features')
    recovery=feature_pool(config.ROOT/'runs/recovery_learning_20261012/features')
    if original.shape!=(945,266) or recovery['z'].shape!=(53,266) or recovery['masks'].sum()!=626:raise ValueError('registered genuine features/masks differ')
    arrays={'mean':original.mean(axis=0,dtype=np.float64),'scale':np.maximum(original.std(axis=0,dtype=np.float64),1e-3),
            'old_z':np.concatenate([original,coupled['z']]),'new_z':recovery['z'],'labels':recovery['labels'],
            'masks':recovery['masks'],'reset_seeds':recovery['reset_seeds']}
    proof={'status':'PASS','source_contexts':53,'executed_teacher_lanes':313,'old_anchors':len(arrays['old_z']),
           'teacher_action_queries':0,'optimizer_updates':0,'seeds':{},'exact_identity_scope':'stored old-support anchors where old distance wins;not all old closed-loop states'}
    for seed in (6101,6102):
        head=bridge.build_head(266,{'head':{'hidden':256}});saved,p=load_checkpoint(config.ROOT/f'runs/recovery_learning_20261012/training/control_{seed}')
        head.load_state_dict(saved['head']);head.eval()
        with torch.inference_mode():base=head(torch.from_numpy(arrays['new_z'])).numpy()
        arrays[f'delta_{seed}']=(arrays['labels']-base).astype(np.float32)
        patch=Patch(arrays,seed);valid_errors=[];old_errors=[]
        for z,b,y,m in zip(arrays['new_z'],base,arrays['labels'],arrays['masks']):
            out,info=patch.apply(z,b,'ungated');valid_errors.extend((np.abs(out-y)*m).ravel())
        if max(valid_errors)>1e-6:raise ValueError('nearest support fails to reproduce legal source labels')
        for z in arrays['old_z']:
            b=np.zeros((6,2),dtype=np.float32);out,info=patch.apply(z,b,'gated');old_errors.append(np.max(np.abs(out-b)))
        if max(old_errors)!=0:raise ValueError('old support exact identity violated')
        proof['seeds'][str(seed)]={'base_sha256':p['sha256'],'legal_source_label_error_max_normalized':float(max(valid_errors)),
                                  'protected_anchor_action_change_max_normalized':float(max(old_errors))}
    common.atomic_npz(config.REPORT/'PATCH_BANK.npz',**arrays)
    proof['patch_sha256']=common.sha256_file(config.REPORT/'PATCH_BANK.npz');common.write_json(config.REPORT/'PATCH_COMPILE.json',proof)
    print('Patch compiled:',proof['old_anchors'],'protected anchors,53 genuine recovery contexts,zero gradient updates.')


if __name__=='__main__':main()
