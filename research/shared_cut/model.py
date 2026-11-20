from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.local_policy_edit.model import Server as OriginalServer
from research.local_policy_edit_v2.model import Patch as HardPatch


class Patch(HardPatch):
    def apply(self,z,base,arm,*,first=False):
        output,info=super().apply(z,base,'hardself')
        if arm=='persistent' or (arm=='one' and first):return output,info
        if arm not in ('base','one'):raise ValueError('unknown common-cut arm')
        info['weight']=0.
        return np.asarray(base,dtype=np.float32).copy(),info


class Server(OriginalServer):
    def __init__(self,cfg,name,run,device='cuda:0'):
        super().__init__(cfg,name,run,'cuda:0')
        with np.load(cfg['patch_file'],allow_pickle=False) as f:self.patch=Patch({k:f[k] for k in f.files},self.seed)
        if any(p.device.type!='cuda' or p.device.index!=0 for p in self.head.parameters()):raise ValueError('head is not on dedicated CUDA:0')
        if any(p.device.type!='cuda' or p.device.index!=0 for p in self.teacher.policy.parameters()):raise ValueError('encoder is not on dedicated CUDA:0')
        state=cfg['states'][0];self.cache=common.episode_unit(state['bank_run'],'first_prediction','common_input')[1]

    def chunk(self,window):
        from research.angular_supervision.runtime import Paused
        path=self.run/'CALLS.json';count=common.read_json(path) if path.exists() else {'attempted':0}
        bank_calls=common.read_json(Path(self.cfg['states'][0]['bank_run'])/'CALLS.json')['attempted']
        if count['attempted']+bank_calls>=self.cfg['max_forward_attempts']:raise Paused('shared-cut cumulative request cap exhausted;exact run retained')
        if self.trace:return super().chunk(window)
        count['attempted']+=1;common.write_json(path,count)
        z=self.cache['z'];b=self.cache['base'];pred,info=self.patch.apply(z,b,self.arm,first=True)
        out=self.stats.unnormalize(pred).astype(np.float32)
        self.trace.append({'z':z.copy(),'base':b.copy(),'prediction':pred.copy(),'out':out.copy(),**info})
        return out
