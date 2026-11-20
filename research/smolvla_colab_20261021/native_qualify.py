"""One excluded root, at most three actual policy controls on the new EGL backend."""
import hashlib
import json
import sys
import time
from . import core as c
from .storage import atomic
from .platform import cloud_admission

def main():
    cloud_admission(300)
    c.offline_environment()
    import torch
    import numpy as np
    from lerobot.policies.factory import make_pre_post_processors
    from .worker import seeded
    sys.path.insert(0,str(c.SOURCE/'work/pushT-so100/src'))
    from env_gym_ee import PushT
    out=c.ROOT/'reports/cloud';out.mkdir(parents=True,exist_ok=True)
    atomic(out/'NATIVE_OPENED.json',{'seed':18102999,'epoch':time.time(),'formal_root':False,'max_controls':3})
    seeded(18102030);model,loading=c.load_pretrained('cpu');model.to('cuda');model.config.device='cuda';model.eval()
    stats=json.loads((c.ROOT/'plans/20261018_smolvla_small_adaptation_pilot/TRAIN_ONLY_STATS.json').read_text('utf8'))['stats']
    pre,post=make_pre_post_processors(model.config,dataset_stats=stats)
    env=PushT(c.XML,max_steps=3);rows=[]
    try:
        obs,_=env.reset(seed=18102999);model.reset()
        # Validate the actual actuator->joint indexing assumption on this exact XML.
        ids=np.asarray(env.act_ids);joints=env.model.actuator_trnid[ids,0];qadr=env.model.jnt_qposadr[joints]
        if not np.array_equal(ids,qadr):raise RuntimeError('Environment qpos mapping differs')
        for t in range(3):
            cloud_admission(10)
            for key in ('cam_top','cam_side'):
                if obs[key].shape!=(224,224,3) or obs[key].max()==obs[key].min():raise ValueError('Black/invalid EGL camera')
            batch=c.inference_batch(obs,pre,c.metadata().features,device='cuda')
            with torch.inference_mode():normal=model.select_action(batch);physical=post(normal)
            a=physical[0].detach().float().cpu().numpy()
            if physical.shape!=(1,2) or not np.isfinite(a).all() or np.any(abs(a)>1):raise ValueError('Invalid native qualification action; no clipping')
            before=env.data.mocap_pos[env.mocap_id].copy();clock=float(env.data.time)
            obs,reward,term,trunc,info=env.step(a)
            after=env.data.mocap_pos[env.mocap_id].copy()
            if not np.allclose(after[:2],a,rtol=0,atol=2e-8) or after[2]!=before[2] or abs(env.data.time-clock-.1)>1e-8:raise RuntimeError('Native physical write/control cadence mismatch')
            rows.append({'t':t,'normalized':normal[0].cpu().tolist(),'physical':a.tolist(),'clock_before':clock,'clock_after':float(env.data.time),
                         'camera_sha256':{key:hashlib.sha256(obs[key].tobytes()).hexdigest() for key in ('cam_top','cam_side')}})
            if term or trunc:break
        atomic(out/'NATIVE_QUALIFICATION.json',{'pass':True,'seed':18102999,'rows':rows,'controls':len(rows),'formal_controls':0,
             'loading_matched':loading['matched_tensors'],'scope':'EGL/cameras/processor/post/finite XY/direct mocap/.1s; no task success claim'})
    finally:env.close()

if __name__=='__main__':main()
