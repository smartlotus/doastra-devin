from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability.training import load_checkpoint
from research.perception_lifecycle.probe import bound_release


class Patch:
    """Nearest recovery residual; exact base reversion when old support wins."""
    def __init__(self,arrays,seed):
        self.mean=arrays['mean'].astype(np.float64);self.scale=arrays['scale'].astype(np.float64)
        self.old=(arrays['old_z'].astype(np.float64)-self.mean)/self.scale
        self.new=(arrays['new_z'].astype(np.float64)-self.mean)/self.scale
        self.delta=arrays[f'delta_{seed}'];self.mask=arrays['masks']

    def apply(self,z,base,arm):
        q=(np.asarray(z,dtype=np.float64)-self.mean)/self.scale
        nd=np.mean((self.new-q)**2,axis=1);od=np.mean((self.old-q)**2,axis=1)
        index=int(np.argmin(nd));dn=float(np.sqrt(nd[index]));do=float(np.sqrt(od.min()))
        gate=0. if do<=dn else (do-dn)/(do+dn)
        weight=0. if arm=='base' else 1. if arm=='ungated' else gate
        if arm not in ('base','ungated','gated'):raise ValueError('unknown policy edit arm')
        correction=(weight*self.delta[index]*self.mask[index]).astype(np.float32)
        # Identity is exact on the protected side; invalid terminal lanes never change.
        output=np.asarray(base,dtype=np.float32).copy() if weight==0 else (base+correction).astype(np.float32)
        return output,{'index':index,'gate':gate,'weight':weight,'new_distance':dn,'old_distance':do}


class Server:
    def __init__(self,cfg,model,run,device='cuda'):
        import torch
        self.cfg=cfg;self.device=device;self.torch=torch;self.arm,seed=model.rsplit('_',1);self.seed=int(seed)
        source=cfg['base'][seed];payload,pointer=load_checkpoint(Path(source['run']))
        if pointer['sha256']!=source['sha256']:raise ValueError('frozen base checkpoint drift')
        self.head=bridge.build_head(266,{'head':{'hidden':256}}).to(device)
        self.head.load_state_dict(payload['head']);self.head.eval()
        for parameter in self.head.parameters():parameter.requires_grad_(False)
        self.stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
        with np.load(cfg['patch_file'],allow_pickle=False) as a:self.patch=Patch({k:a[k] for k in a.files},self.seed)
        self.teacher=bridge.TeacherConditioningServer(bridge.load_protocol(),device=device);self.teacher.load()
        if hasattr(self.teacher.policy.diffusion,'unet'):raise ValueError('unused denoiser still resident')
        self.run=Path(run);self.trace=[]

    def chunk(self,window):
        from research.angular_supervision.runtime import Paused
        count_path=self.run/'CALLS.json';count=common.read_json(count_path) if count_path.exists() else {'attempted':0}
        if count['attempted']>=self.cfg['max_forward_attempts']:raise Paused('registered local-edit call allowance exhausted')
        count['attempted']+=1;common.write_json(count_path,count)
        z=self.teacher.conditioning(window)
        with self.torch.inference_mode():base=self.head(self.torch.as_tensor(z,device=self.device)[None])[0].cpu().numpy()
        prediction,info=self.patch.apply(z,base,self.arm)
        out=self.stats.unnormalize(prediction).astype(np.float32)
        if not np.isfinite(out).all():raise ValueError('nonfinite edited command')
        self.trace.append({'z':z.copy(),'base':base.copy(),'prediction':prediction.copy(),'out':out.copy(),**info})
        return out

    def synchronize(self):self.torch.cuda.synchronize()

    def close(self):
        if self.teacher._server.backend is not None:
            bound_release(self.teacher._server.backend);self.teacher._server.backend=None
        self.head.cpu();del self.head;self.torch.cuda.empty_cache()
