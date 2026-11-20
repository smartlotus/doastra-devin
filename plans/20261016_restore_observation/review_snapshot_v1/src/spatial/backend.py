"""Real MuJoCo/LeRobot adapter; all imports occur after containment checks."""
import gc
import math
import random
import sys
import time
from collections import deque
from .core import source_files,variants,yaw_error
from .runtime import check_runtime

class RealBackend:
    def __init__(self,device="cuda",expected=None):
        check_runtime()
        from .runtime import prepare_local_backbone
        prepare_local_backbone()
        self.expected=expected
        import numpy as np
        import torch
        # torchvision does not honor HF_HUB_OFFLINE. Cache must be prepared locally.
        def deny_download(*args,**kwargs):
            raise RuntimeError("Network model download disabled; supply verified local cache")
        torch.hub.download_url_to_file=deny_download
        import mujoco
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
        self.np=np; self.torch=torch; self.mj=mujoco
        if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; no silent CPU fallback")
        self.device=torch.device(device); self.paths=source_files()
        # Read-only source import; -B prohibits bytecode writes.
        sys.path.insert(0,str(self.paths["env_source"]))
        from env_gym_ee import PushT
        from helper import t_region_coverage
        self.coverage=t_region_coverage
        self.env=PushT(str(self.paths["xml"]),max_steps=1000)
        self.meta=LeRobotDatasetMetadata(str(self.paths["dataset"].absolute()))
        self.bundle=None; self.variant=None
        self.ee=mujoco.mj_name2id(self.env.model,mujoco.mjtObj.mjOBJ_BODY,"Fixed_Jaw")
        if self.ee<0:
            self.env.close()
            raise ValueError("Missing verified actual end-effector body Fixed_Jaw")

    def before_stage(self,config):
        from .runtime import require_idle
        require_idle(str(self.device),config["gpu_wait_minutes"])

    def load(self,variant):
        if self.variant==variant: return
        self.bundle=None; gc.collect()
        if self.torch.cuda.is_available(): self.torch.cuda.empty_cache()
        from lerobot.policies.factory import get_policy_class,make_pre_post_processors
        v=variants()[variant]; ckpt=self.paths[v["type"]]
        if self.expected is not None:
            from .core import file_hash
            for p in ckpt.iterdir():
                if p.is_file() and (str(p) not in self.expected or file_hash(p)!=self.expected[str(p)]["sha256"]):
                    raise ValueError(f"Checkpoint drift before loading: {p}")
        policy=get_policy_class(v["type"]).from_pretrained(str(ckpt.absolute()))
        policy.eval().to(self.device)
        pre,post=make_pre_post_processors(policy.config,dataset_stats=self.meta.stats,
                                          pretrained_path=str(ckpt.absolute()))
        if v["type"]=="act":
            from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
            if policy.config.chunk_size!=16: raise ValueError("ACT checkpoint chunk_size drift")
            policy.config.n_action_steps=v["steps"]; policy.config.temporal_ensemble_coeff=v["te"]
            if v["te"] is None:
                if hasattr(policy,"temporal_ensembler"): del policy.temporal_ensembler
                policy._action_queue=deque([],maxlen=v["steps"])
            else:
                policy.temporal_ensembler=ACTTemporalEnsembler(v["te"],16)
                if hasattr(policy,"_action_queue"): del policy._action_queue
        else:
            if policy.config.num_train_timesteps!=100 or policy.config.noise_scheduler_type!="DDPM":
                raise ValueError("Expected original 100-step DDPM")
        policy.reset()
        self.bundle=(policy,pre,post,v["type"]); self.variant=variant

    def reset(self,condition,seed):
        env=self.env; np=self.np
        env.target_xy=None
        obs,_=env.reset(seed=seed)
        delta=np.asarray(condition["delta"],dtype=float)
        if delta.shape!=(2,) or not np.isfinite(delta).all() or np.linalg.norm(delta)>.15:
            raise ValueError("condition outside implementation envelope")
        if condition["kind"] in ("target","joint"):
            env.model.body_pos[env.sign_body,:2]=env.sign_home_xy+delta
        if condition["kind"] in ("object","joint"):
            env.data.qpos[env.t_qpos_adr:env.t_qpos_adr+2]+=delta
        self.mj.mj_forward(env.model,env.data)
        return env.get_observation()

    def truth(self,obs):
        env=self.env; np=self.np
        block=env.model.body("T_block").id; target=env.sign_body
        b=env.data.xpos[block,:2].copy(); g=env.data.xpos[target,:2].copy()
        by=math.atan2(env.data.xmat[block,3],env.data.xmat[block,0])
        gy=math.atan2(env.data.xmat[target,3],env.data.xmat[target,0])
        err=yaw_error(by,gy); distance=float(np.linalg.norm(b-g))
        return {"block_xy":b,"target_xy":g,"block_yaw":by,"target_yaw":gy,
                "ee_xy":env.data.xpos[self.ee,:2].copy(),
                "joint_state":np.asarray([obs[n] for n in env.act_names]),
                "dxy":distance,"yaw_error_deg":err,"coverage":float(self.coverage(env.model,env.data))}

    def action(self,obs):
        from lerobot.policies.utils import build_inference_frame
        torch=self.torch
        policy,pre,post,ptype=self.bundle
        with torch.inference_mode():
            frame=build_inference_frame(observation=obs,ds_features=self.meta.features,device=self.device)
            tensor=pre(frame)
            if ptype=="act":
                for k,t in list(tensor.items()):
                    if isinstance(t,torch.Tensor) and t.ndim>1 and t.shape[1]==1 and k.startswith("observation."):
                        tensor[k]=t.squeeze(1)
            if self.device.type=="cuda": torch.cuda.synchronize()
            start=time.perf_counter()
            value=post(policy.select_action(tensor))
            if isinstance(value,dict): value=value["action"]
            result=value[0].detach().cpu().numpy()
            if self.device.type=="cuda": torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
        if result.shape!=(2,) or not self.np.isfinite(result).all(): raise ValueError("nonfinite/invalid policy action")
        return result,elapsed

    def episode(self,job,max_steps):
        self.load(job["variant"]); torch=self.torch; np=self.np
        self.env.max_steps=max_steps
        obs=self.reset(job["condition"],job["seed"])
        # Warmup is outside measured rollout; reset history/RNG afterwards.
        self.bundle[0].reset()
        self.action(obs)
        seed=job["inference_seed"]
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        obs=self.reset(job["condition"],job["seed"]); self.bundle[0].reset()
        start=time.perf_counter(); states=[self.truth(obs)]; actions=[]; latency=[]
        initial=states[0]["dxy"]<=.015 and states[0]["yaw_error_deg"]<=5
        success=False
        for _ in range(max_steps):
            action,ms=self.action(obs)
            obs,_,terminated,truncated,info=self.env.step(action)
            current=self.truth(obs)
            success=current["dxy"]<=.015 and current["yaw_error_deg"]<=5
            if bool(terminated)!=bool(success): raise ValueError("New truth predicate differs from original")
            states.append(current); actions.append(action); latency.append(ms)
            callback=getattr(self,"progress_callback",None)
            if callback and (len(actions)%10==0 or success or truncated):
                callback(episode_steps=len(actions),episode_limit=max_steps,
                         episode_wall_s=time.perf_counter()-start)
            if success or truncated: break
        n=len(actions)
        arrays={k:np.asarray([s[k] for s in states]) for k in states[0]}
        arrays["t"]=np.arange(n+1)*.1; arrays["action_xy"]=np.asarray(actions)
        last=states[-1]
        row={"steps":n,"success":bool(success),"initial_success":bool(initial),"valid":not bool(initial),
             "timeout":not bool(success) and n>=max_steps,"wall_s":time.perf_counter()-start,
             "task_sim_time_s":n*.1,"policy_calls":n,"network_forward_count":None,
             "latency_ms_p50":float(np.percentile(latency,50)),
             "latency_ms_p95":float(np.percentile(latency,95)),"policy_compute_ms":sum(latency),
             "timing_scope":"select_action+postprocessor+cpu_copy; excludes rendering/preprocessor",
             "final_dxy":last["dxy"],"final_dx":float(last["block_xy"][0]-last["target_xy"][0]),
             "final_dy":float(last["block_xy"][1]-last["target_xy"][1]),
             "final_yaw_error_deg":last["yaw_error_deg"],"coverage":last["coverage"],
             "feasibility":"confirmed_by_policy" if success and not initial else "unknown",
             "ee_body":"Fixed_Jaw"}
        return row,arrays

    def close(self):
        if getattr(self,"env",None): self.env.close()
        self.bundle=None
        gc.collect()
        if self.torch.cuda.is_available(): self.torch.cuda.empty_cache()

class FakeBackend:
    """Deterministic test double. Never selected by formal launch."""
    def episode(self,job,max_steps):
        import numpy as np
        n=min(max_steps,3)
        arrays={"t":np.arange(n+1)*.1,"action_xy":np.zeros((n,2)),
                "block_xy":np.zeros((n+1,2)),"target_xy":np.ones((n+1,2))*.25,
                "block_yaw":np.zeros(n+1),"target_yaw":np.zeros(n+1),
                "ee_xy":np.zeros((n+1,2)),"joint_state":np.zeros((n+1,5)),
                "dxy":np.ones(n+1)*math.sqrt(.125),"yaw_error_deg":np.zeros(n+1),
                "coverage":np.zeros(n+1)}
        return {"steps":n,"success":False,"initial_success":False,"valid":True,"timeout":True,
                "wall_s":.001,"final_dxy":math.sqrt(.125),"final_yaw_error_deg":0.,
                "final_dx":-.25,"final_dy":-.25,"coverage":0.,"task_sim_time_s":n*.1},arrays
    def close(self): pass






