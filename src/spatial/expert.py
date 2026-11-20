"""Privileged model-predictive pushing expert. Live states change only via physics."""
import math,time
import numpy as np
from .core import source_files,yaw_error
from .runtime import check_runtime,Paused

def expert_config():
    return {"version":"push-primitive-v2-f32","max_steps":500,"hold_steps":10,"max_action_delta":.012,
            "action_low":[.075,-.17],"action_high":[.39,.17],"max_candidates":48,
            "max_primitives":25,"max_seconds":240.,"approach_clearance":.016,
            "route_radius":.09,"stroke_lengths":[.018,.035,.055],
            "pos_tol":.015,"yaw_tol_deg":5.,"replay_tol":1e-6,
            "max_idle_fraction":.8}

def validate_expert_config(c):
    if set(c)!=set(expert_config()): raise ValueError("expert config fields")
    if c["version"] not in ("push-primitive-v1","push-primitive-v2-f32"): raise ValueError("expert version")
    for key in ("max_steps","hold_steps","max_candidates","max_primitives"):
        if type(c[key]) is not int or c[key]<1: raise ValueError(key)
    for key in ("max_action_delta","max_seconds","approach_clearance","route_radius","pos_tol","yaw_tol_deg","replay_tol"):
        if not math.isfinite(c[key]) or c[key]<=0: raise ValueError(key)
    low=np.asarray(c["action_low"]); high=np.asarray(c["action_high"])
    if low.shape!=(2,) or high.shape!=(2,) or not np.isfinite([low,high]).all() or not (low<high).all():
        raise ValueError("action bounds")
    if c["hold_steps"]>=c["max_steps"] or c["max_steps"]>1000: raise ValueError("step limits")
    if not c["stroke_lengths"] or any(not math.isfinite(x) or x<=0 for x in c["stroke_lengths"]): raise ValueError("stroke_lengths")
    if not 0<=c["max_idle_fraction"]<=1: raise ValueError("idle limit")
    return c

def pose_cost(block,yaw,goal,goal_yaw):
    angle=math.atan2(math.sin(yaw-goal_yaw),math.cos(yaw-goal_yaw))
    return float(np.sum((block-goal)**2)+.0036*angle**2)

def contact_primitives(block,yaw,goal,goal_yaw,c):
    # CCW outline of the union of the two T rectangles; inward stroke enters contact.
    vertices=np.array([[-.015,-.05],[.015,-.05],[.015,.02],[.05,.02],
                       [.05,.05],[-.05,.05],[-.05,.02],[-.015,.02]])
    R=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
    vertices=vertices@R.T+block
    result=[]
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        edge=b-a; normal=np.array([edge[1],-edge[0]])/np.linalg.norm(edge)
        for fraction in (.2,.5,.8):
            contact=a+(b-a)*fraction
            approach=contact+normal*c["approach_clearance"]
            desired=goal-block
            directions=[-normal]
            if np.linalg.norm(desired)>.001:
                mixed=-normal+.8*desired/np.linalg.norm(desired)
                if np.dot(mixed,-normal)>0: directions.append(mixed/np.linalg.norm(mixed))
            for direction in directions:
                for length in c["stroke_lengths"]:
                    result.append((approach.copy(),contact+direction*length))
    return result

class ExpertWorld:
    def __init__(self):
        check_runtime()
        import mujoco
        self.mj=mujoco
        self.model=mujoco.MjModel.from_xml_path(str(source_files()["xml"]))
        self.data=mujoco.MjData(self.model)
        self.renderer=None
        self.block=self.model.body("T_block").id; self.sign=self.model.body("T_sign").id
        self.ee=self.model.body("Fixed_Jaw").id
        self.qadr=int(self.model.jnt_qposadr[self.model.body_jntadr[self.block]])
        self.names=["Rotation","Pitch","Elbow","Wrist_Pitch","Wrist_Roll"]
        self.ids=np.array([self.model.actuator(n).id for n in self.names])
        self.mocap=int(self.model.body("target_mocap").mocapid[0])
        self.home=self.model.body_pos[self.sign,:2].copy()
        self.substeps=int(.1/self.model.opt.timestep)
        self.spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self.state_size=mujoco.mj_stateSize(self.model,self.spec)
        self.trial=mujoco.MjData(self.model)
    def reset(self,condition,seed):
        mj=self.mj; d=self.data
        mj.mj_resetDataKeyframe(self.model,d,0)
        rng=np.random.default_rng(seed)
        d.qpos[self.qadr:self.qadr+2]=[rng.uniform(.2,.3),rng.uniform(-.05,.05)]
        d.qpos[self.qadr+2]=.01
        rad=rng.uniform(-.5,.5)
        d.qpos[self.qadr+3:self.qadr+7]=[np.cos(rad),0,0,np.sin(rad)]
        delta=np.asarray(condition["delta"])
        self.model.body_pos[self.sign,:2]=self.home+(delta if condition["kind"] in ("target","joint") else 0)
        if condition["kind"] in ("object","joint"): d.qpos[self.qadr:self.qadr+2]+=delta
        mj.mj_forward(self.model,d)
    def snapshot(self):
        state=np.empty(self.state_size)
        self.mj.mj_getState(self.model,self.data,state,self.spec)
        return state
    def restore_trial(self,state):
        self.mj.mj_setState(self.model,self.trial,state,self.spec)
        self.mj.mj_forward(self.model,self.trial)
        return self.trial
    def advance(self,data,action):
        action=np.asarray(action,dtype=np.float32).reshape(-1)
        if action.shape!=(2,) or not np.isfinite(action).all(): raise ValueError("expert action")
        data.mocap_pos[self.mocap,:2]=action
        for _ in range(self.substeps):
            data.ctrl[self.ids]=data.qpos[self.ids]
            self.mj.mj_step(self.model,data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all(): raise ValueError("nonfinite physics")
    def truth(self,data=None):
        d=self.data if data is None else data
        b=d.xpos[self.block,:2].copy(); g=d.xpos[self.sign,:2].copy()
        by=math.atan2(d.xmat[self.block,3],d.xmat[self.block,0])
        gy=math.atan2(d.xmat[self.sign,3],d.xmat[self.sign,0])
        return {"block_xy":b,"target_xy":g,"block_yaw":by,"target_yaw":gy,
                "ee_xy":d.xpos[self.ee,:2].copy(),"joint_state":d.qpos[self.ids].copy(),
                "dxy":float(np.linalg.norm(b-g)),"yaw_error_deg":yaw_error(by,gy),
                "mocap_xy":d.mocap_pos[self.mocap,:2].copy(),"block_z":float(d.xpos[self.block,2])}
    def observation(self):
        if self.renderer is None: self.renderer=self.mj.Renderer(self.model,height=224,width=224)
        images=[]
        for camera in ("top_view","side_view"):
            self.renderer.update_scene(self.data,camera=camera)
            images.append(self.renderer.render().copy())
        return images
    def close(self):
        if self.renderer is not None: self.renderer.close(); self.renderer=None

def interpolate_path(start,waypoints,c):
    current=np.asarray(start,dtype=float); result=[]
    for target in waypoints:
        target=np.clip(target,c["action_low"],c["action_high"])
        distance=np.linalg.norm(target-current)
        n=max(1,int(math.ceil(distance/c["max_action_delta"])))
        for j in range(1,n+1): result.append(current+(target-current)*j/n)
        current=target
    return result

def route_primitive(start,block,approach,end,c,reverse=False):
    radius=c["route_radius"]
    s=start-block; a=approach-block
    sangle=math.atan2(s[1],s[0]); aangle=math.atan2(a[1],a[0])
    turn=math.atan2(math.sin(aangle-sangle),math.cos(aangle-sangle))
    if reverse: turn=turn-2*math.pi if turn>0 else turn+2*math.pi
    waypoints=[]
    if abs(turn)>.45:
        n=max(2,int(math.ceil(abs(turn)/.4)))
        waypoints=[block+radius*np.array([math.cos(sangle+turn*i/n),math.sin(sangle+turn*i/n)]) for i in range(n+1)]
    waypoints.extend([approach,end])
    return interpolate_path(start,waypoints,c)

class ShootingExpert:
    def __init__(self,world,config):
        self.world=world; self.c=validate_expert_config(config); self.rng=np.random.default_rng(0)
        self.rollouts=0
    def plan(self,deadline,seed=0):
        w=self.world; c=self.c; before=w.snapshot(); truth=w.truth()
        b=truth["block_xy"]; g=truth["target_xy"]; yaw=truth["block_yaw"]; gy=truth["target_yaw"]
        candidates=contact_primitives(b,yaw,g,gy,c)
        desired_angle=math.atan2(math.sin(gy-yaw),math.cos(gy-yaw))
        def rank(pair):
            approach,end=pair; force=end-approach; force=force/max(np.linalg.norm(force),1e-9)
            contact=approach-b
            torque=contact[0]*force[1]-contact[1]*force[0]
            gain=float(np.dot(g-b,force))+.08*desired_angle*torque
            return gain-.015*np.linalg.norm(approach-truth["mocap_xy"])
        ranked=sorted(candidates,key=rank,reverse=True)
        rng=np.random.default_rng(seed)
        n=c["max_candidates"]
        choice=ranked[:max(1,n//2)]
        remaining=ranked[max(1,n//2):]
        if remaining:
            choice.extend(remaining[i] for i in rng.choice(len(remaining),min(n-len(choice),len(remaining)),replace=False))
        best=None; bestscore=float("inf")
        for approach,end in choice:
            if time.monotonic()>deadline: break
            path=route_primitive(truth["mocap_xy"],b,approach,end,c)
            d=w.restore_trial(before)
            try:
                for action in path: w.advance(d,action)
                t=w.truth(d)
                cost=pose_cost(t["block_xy"],t["block_yaw"],g,gy)
                if t["block_z"]<0 or t["block_z"]>.08: cost+=1.
                cost+=len(path)*1e-7
                if cost<bestscore: bestscore=cost; best=path
            except ValueError: continue
            self.rollouts+=1
        if not np.array_equal(before,w.snapshot()): raise AssertionError("Planner mutated live integration state")
        if best is None: raise TimeoutError("No candidate evaluated within expert budget")
        return best,bestscore

def quality_gate(trace,metadata,c):
    reasons=[]
    if metadata.get("initial_success"): reasons.append("initial_success")
    n=len(trace.get("action_xy",[]))
    if n<1: reasons.append("no_actions")
    if n>c["max_steps"]: reasons.append("step_budget")
    for key in ("action_xy","dxy","yaw_error_deg","t"):
        if key not in trace or not np.isfinite(trace[key]).all(): reasons.append("nonfinite_or_missing_"+key)
    if reasons and any(r.startswith("nonfinite") for r in reasons): return {"accepted":False,"reasons":reasons}
    d=np.asarray(trace["dxy"]); a=np.asarray(trace["yaw_error_deg"])
    if len(d)!=n+1 or len(a)!=n+1:
        return {"accepted":False,"reasons":reasons+["time_alignment"],"steps":n}
    actual_initial=bool(d[0]<=c["pos_tol"] and a[0]<=c["yaw_tol_deg"])
    if bool(metadata.get("initial_success"))!=actual_initial: reasons.append("initial_flag_inconsistent")
    hold=c["hold_steps"]
    if len(d)<hold+1 or not ((d[-hold-1:]<=c["pos_tol"])&(a[-hold-1:]<=c["yaw_tol_deg"])).all():
        reasons.append("not_stably_successful")
    actions=np.asarray(trace["action_xy"])
    if n:
        if actions.shape!=(n,2): reasons.append("action_shape")
        else:
            if ((actions<np.asarray(c["action_low"])-1e-8)|(actions>np.asarray(c["action_high"])+1e-8)).any():
                reasons.append("action_bounds")
            if "mocap_xy" in trace:
                speed=np.linalg.norm(actions-np.asarray(trace["mocap_xy"])[:-1],axis=1)
                if (speed>c["max_action_delta"]+1e-7).any(): reasons.append("action_speed")
            if n>1 and np.mean(np.linalg.norm(np.diff(actions,axis=0),axis=1)<1e-6)>c["max_idle_fraction"]:
                reasons.append("mostly_idle")
    replay=metadata.get("replay_max_error")
    if replay is None or not math.isfinite(replay) or replay>c["replay_tol"]: reasons.append("replay_unverified")
    if metadata.get("capture_rgb") is not True: reasons.append("rgb_not_captured")
    else:
        for camera in ("cam_top","cam_side"):
            if camera not in trace or trace[camera].shape!=(n+1,224,224,3) or trace[camera].dtype!=np.uint8:
                reasons.append("rgb_shape_or_dtype_"+camera)
    for key,width in (("block_xy",2),("target_xy",2),("joint_state",5),("mocap_xy",2)):
        if key not in trace or trace[key].shape!=(n+1,width) or not np.isfinite(trace[key]).all():
            reasons.append("state_shape_"+key)
    if "block_z" not in trace or not np.isfinite(trace["block_z"]).all() or (
        (trace["block_z"]<0)|(trace["block_z"]>.08)).any(): reasons.append("invalid_block_height")
    if "block_xy" in trace and "target_xy" in trace:
        expected=np.linalg.norm(trace["block_xy"]-trace["target_xy"],axis=1)
        if expected.shape!=d.shape or not np.allclose(expected,d,atol=1e-8): reasons.append("distance_inconsistent")
    if "block_yaw" in trace and "target_yaw" in trace:
        angle=np.abs(np.degrees(np.arctan2(np.sin(trace["block_yaw"]-trace["target_yaw"]),
                                         np.cos(trace["block_yaw"]-trace["target_yaw"]))))
        if angle.shape!=a.shape or not np.allclose(angle,a,atol=1e-6): reasons.append("yaw_inconsistent")
    else: reasons.append("missing_yaw")
    if np.shape(trace["t"])!=(n+1,) or not np.allclose(trace["t"],np.arange(n+1)*.1): reasons.append("timestamps")
    return {"accepted":not reasons,"reasons":reasons,"steps":n}








