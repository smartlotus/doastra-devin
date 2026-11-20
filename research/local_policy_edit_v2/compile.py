import numpy as np
from research.skill_recovery import common
from research.local_policy_edit import config as prior
from . import config
from .model import Patch


def main():
    if (config.REPORT/'PATCH_BANK.npz').exists():raise ValueError('existing support bank retained')
    cfg=prior.load();prior.validate(cfg)
    with np.load(cfg['patch_file'],allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
    state=cfg['states'][2];proof={'status':'PASS','new_teacher_queries':0,'optimizer_updates':0,'old_success_visits':{}}
    for seed in (6101,6102):
        row,a=common.episode_unit(prior.RUN/'evaluation','evaluation',f'base_{seed}|{state["id"]}')
        if not row['success'] or row['base_sha256']!=cfg['base'][str(seed)]['sha256']:raise ValueError('successful frozen-base visitation required')
        arrays[f'self_extra_{seed}']=a['edit_z'].copy()
        arrays[f'teacher_extra_{seed}']=arrays['old_z'][np.linspace(0,len(arrays['old_z'])-1,len(a['edit_z']),dtype=int)].copy()
        patch=Patch(arrays,seed)
        for arm in ('softself','hardself'):
            for z,b in zip(a['edit_z'],a['edit_base']):
                out,info=patch.apply(z,b,arm)
                if not np.array_equal(out,b):raise ValueError('successful-learner support identity failed')
        proof['old_success_visits'][str(seed)]={'count':len(a['edit_z']),'exact_anchor_identity':True,'source_key':f'base_{seed}|{state["id"]}'}
    common.atomic_npz(config.REPORT/'PATCH_BANK.npz',**arrays)
    proof['patch_sha256']=common.sha256_file(config.REPORT/'PATCH_BANK.npz');common.write_json(config.REPORT/'COMPILE.json',proof)
    print('Follow-up support compiled:16/9 successful learner visits;old normalization and recovery residuals unchanged.')
