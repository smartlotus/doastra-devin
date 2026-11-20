import numpy as np
from research.local_policy_edit.model import Patch as OriginalPatch,Server as OriginalServer


class Patch(OriginalPatch):
    def __init__(self,arrays,seed):
        super().__init__(arrays,seed);self.seed=seed
        self.teacher_old=np.concatenate([arrays['old_z'],arrays[f'teacher_extra_{seed}']])
        self.self_old=np.concatenate([arrays['old_z'],arrays[f'self_extra_{seed}']])

    def apply(self,z,base,arm):
        if arm not in ('harddemo','softself','hardself'):raise ValueError('unknown registered follow-up arm')
        old=self.teacher_old if arm=='harddemo' else self.self_old
        self.old=(old.astype(np.float64)-self.mean)/self.scale
        _,info=super().apply(z,base,'gated')
        weight=info['gate'] if arm=='softself' else float(info['new_distance']<info['old_distance'])
        output=np.asarray(base,dtype=np.float32).copy() if weight==0 else (base+weight*self.delta[info['index']]*self.mask[info['index']]).astype(np.float32)
        info['weight']=weight;return output,info


class Server(OriginalServer):
    def __init__(self,cfg,name,run,device='cuda'):
        super().__init__(cfg,name,run,device)
        with np.load(cfg['patch_file'],allow_pickle=False) as a:self.patch=Patch({k:a[k] for k in a.files},self.seed)
