import numpy as np
from research.local_policy_edit.model import Server as BaseServer
from research.local_policy_edit_v2.model import Patch as HardPatch


class Patch(HardPatch):
    def __init__(self,arrays,seed):
        super().__init__(arrays,seed)
        self.trajectory_ids=np.asarray(arrays['reset_seeds'])
        self.reset()

    def reset(self):
        self.cursor=None;self.exhausted=False

    def apply(self,z,base,arm):
        out,info=super().apply(z,base,'hardself')
        if arm=='stateless':return out,info
        if arm!='sequence':raise ValueError('unknown temporal arm')
        if info['weight']==0 or self.exhausted:
            info['weight']=0.
            return np.asarray(base,dtype=np.float32).copy(),info
        if self.cursor is None:self.cursor=info['index']
        idx=self.cursor;info['index']=idx
        out=(base+self.delta[idx]*self.mask[idx]).astype(np.float32)
        if idx+1==len(self.new) or self.trajectory_ids[idx+1]!=self.trajectory_ids[idx]:self.exhausted=True
        else:self.cursor=idx+1
        return out,info


class Server(BaseServer):
    def __init__(self,cfg,name,run,device='cuda'):
        super().__init__(cfg,name,run,device)
        with np.load(cfg['patch_file'],allow_pickle=False) as f:self.patch=Patch({k:f[k] for k in f.files},self.seed)

    def chunk(self,window):
        # Reused episode runner clears trace before each uncommitted episode.
        if not self.trace:self.patch.reset()
        return super().chunk(window)
