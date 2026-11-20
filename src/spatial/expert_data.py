"""Validated synthetic demonstrations, explicit source and temporal alignment."""
import io,time,uuid
from pathlib import Path
import numpy as np
from .core import ROOT,inside,write_json,read_json,atomic_bytes,file_hash,digest,conditions
from .expert import ExpertWorld,ShootingExpert,expert_config,validate_expert_config,quality_gate
from .runtime import Paused,code_fingerprint,resource_fingerprint,snapshot_input_dirs

def generate_episode(world,job,c,capture_rgb=True):
    validate_expert_config(c)
    if c["version"]!=expert_config()["version"]:
        raise ValueError("Legacy expert configuration is verification-only; use current generation version")
    world.reset(job["condition"],job["seed"])
    initial=world.truth(); initial_ok=initial["dxy"]<=c["pos_tol"] and initial["yaw_error_deg"]<=c["yaw_tol_deg"]
    states=[initial]; actions=[]; images=[world.observation()] if capture_rgb else []
    snapshots=[world.data.qpos.copy()]
    planner=ShootingExpert(world,c); start=time.monotonic(); deadline=start+c["max_seconds"]
    stable=0; reason="max_primitives"; plans=[]
    for primitive in range(c["max_primitives"]):
        if (ROOT/"STOP").exists(): raise Paused("STOP requested during expert generation")
        if time.monotonic()>=deadline: reason="time_budget"; break
        try: path,predicted=planner.plan(deadline,seed=job["seed"]+primitive*100003)
        except TimeoutError: reason="time_budget"; break
        plans.append({"primitive":primitive,"planned_steps":len(path),"predicted_cost":predicted})
        print(f'expert {job["seed"]} primitive={primitive} steps={len(actions)} dxy={states[-1]["dxy"]:.4f} yaw={states[-1]["yaw_error_deg"]:.1f}',flush=True)
        for action in path:
            if len(actions)>=c["max_steps"] or time.monotonic()>deadline: break
            world.advance(world.data,action)
            actions.append(world.data.mocap_pos[world.mocap,:2].copy()); states.append(world.truth()); snapshots.append(world.data.qpos.copy())
            if capture_rgb: images.append(world.observation())
            current=states[-1]
            if current["dxy"]<=c["pos_tol"] and current["yaw_error_deg"]<=c["yaw_tol_deg"]:
                # Continue real physics for stable hold; never terminate at a lucky crossing.
                for _ in range(c["hold_steps"]):
                    if len(actions)>=c["max_steps"]: break
                    stop=world.data.mocap_pos[world.mocap,:2].copy()
                    world.advance(world.data,stop)
                    actions.append(world.data.mocap_pos[world.mocap,:2].copy()); states.append(world.truth()); snapshots.append(world.data.qpos.copy())
                    if capture_rgb: images.append(world.observation())
                    t=states[-1]
                    if t["dxy"]<=c["pos_tol"] and t["yaw_error_deg"]<=c["yaw_tol_deg"]: stable+=1
                    else: stable=0; break
                break
        if stable>=c["hold_steps"]: reason="stable_success"; break
        if len(actions)>=c["max_steps"]: reason="step_budget"; break
    trace={k:np.asarray([s[k] for s in states]) for k in states[0]}
    trace["qpos"]=np.asarray(snapshots)
    trace["action_xy"]=np.asarray(actions,dtype=float).reshape(-1,2)
    trace["t"]=np.arange(len(states))*.1
    if capture_rgb:
        trace["cam_top"]=np.stack([x[0] for x in images]); trace["cam_side"]=np.stack([x[1] for x in images])
    replay_error=None
    if reason=="stable_success":
        world.reset(job["condition"],job["seed"])
        replay_error=float(np.max(np.abs(world.data.qpos-trace["qpos"][0])))
        for i,action in enumerate(actions):
            world.advance(world.data,action)
            replay_error=max(replay_error,float(np.max(np.abs(world.data.qpos-trace["qpos"][i+1]))))
    metadata={"source":"simulation_expert","expert":"privileged_primitive_shooting",
              "initial_success":bool(initial_ok),"capture_rgb":bool(capture_rgb),
              "replay_max_error":replay_error,"termination_reason":reason,
              "planning_rollouts":planner.rollouts,"plans":plans,"wall_s":time.monotonic()-start,
              "learner_uses_privileged_state":False,"job":job}
    gate=quality_gate(trace,metadata,c)
    return trace,metadata,gate

def save_episode(run,job,trace,metadata,gate,c):
    run=inside(ROOT,run)
    key=digest(job)
    buf=io.BytesIO(); np.savez_compressed(buf,**trace)
    payload=buf.getvalue(); h=__import__("hashlib").sha256(payload).hexdigest()
    artifact=run/"episodes"/(key+"_"+h+".npz")
    if not artifact.exists(): atomic_bytes(artifact,payload)
    row={"id":key,"path":str(artifact),"sha256":h,"source":"simulation_expert",
         "split":job["split"],"cell":job["condition"]["id"],"support":job["condition"]["id"]=="home",
         "seed":job["seed"],"condition":job["condition"],"expert_config":c,
         "frames":len(trace["action_xy"]),"quality":gate,"metadata":metadata}
    receipt=run/"receipts"/(key+".json")
    write_json(receipt,row)
    return row

def verify_episode(row):
    path=inside(ROOT,row["path"])
    if file_hash(path)!=row["sha256"]: raise ValueError("expert artifact hash")
    c=validate_expert_config(row["expert_config"])
    with np.load(path,allow_pickle=False) as a:
        n=row["frames"]
        for key,shape in {"cam_top":(n+1,224,224,3),"cam_side":(n+1,224,224,3),
                          "joint_state":(n+1,5),"qpos":(n+1,None),"action_xy":(n,2)}.items():
            if key not in a:
                if key.startswith("cam") and not row["metadata"]["capture_rgb"]: continue
                raise ValueError("missing "+key)
            wrong_shape=(a[key].ndim!=2 or len(a[key])!=n+1) if key=="qpos" else a[key].shape!=shape
            if wrong_shape: raise ValueError("shape "+key)
            if not np.isfinite(a[key]).all(): raise ValueError("finite "+key)
        if not np.allclose(a["t"],np.arange(n+1)*.1): raise ValueError("time")
        gate=quality_gate(a,row["metadata"],c)
        if gate!=row["quality"]: raise ValueError("quality gate mismatch")
    return gate

def collect(run,jobs,c,hours=24.,minimum_train_per_cell=1):
    run=inside(ROOT,run); run.mkdir(parents=True,exist_ok=True)
    identity={"config":c,"jobs":jobs,"code":code_fingerprint(),"resources":resource_fingerprint(),
              "hours":hours,"minimum_train_per_cell":minimum_train_per_cell}
    mf=run/"manifest.json"
    if mf.exists():
        if read_json(mf)!=identity: raise ValueError("Expert resume identity drift")
    else: write_json(mf,identity)
    clock=run/"elapsed.json"
    prior=read_json(clock)["seconds"] if clock.exists() else 0.
    started=time.monotonic()
    input_directories=snapshot_input_dirs()
    world=ExpertWorld(); rows=[]
    try:
        for job in jobs:
            receipt=run/"receipts"/(digest(job)+".json")
            if receipt.exists():
                row=read_json(receipt); verify_episode(row); rows.append(row); continue
            if (ROOT/"STOP").exists(): raise Paused("Expert STOP marker")
            if prior+time.monotonic()-started+c["max_seconds"]>hours*3600:
                raise Paused("Expert cumulative budget insufficient for next attempt")
            # Reserve the attempt's maximum before entering it. A hard crash cannot erase spent budget.
            write_json(clock,{"seconds":prior+time.monotonic()-started+c["max_seconds"],
                              "reservation_for":digest(job)},overwrite=True)
            trace,meta,gate=generate_episode(world,job,c)
            row=save_episode(run,job,trace,meta,gate,c); verify_episode(row); rows.append(row)
            elapsed=prior+time.monotonic()-started
            write_json(clock,{"seconds":elapsed},overwrite=True)
            write_json(run/"heartbeat.json",{"completed":len(rows),"expected":len(jobs),
                       "accepted":sum(r["quality"]["accepted"] for r in rows),"seconds":elapsed},overwrite=True)
    except BaseException as exc:
        write_json(run/("failure_"+uuid.uuid4().hex+".json"),
                   {"error":repr(exc),"completed":len(rows),"expected":len(jobs)})
        raise
    finally:
        world.close()
        write_json(clock,{"seconds":prior+time.monotonic()-started},overwrite=True)
    accepted=[r for r in rows if r["quality"]["accepted"]]
    counts={}
    for row in rows:
        key=row["split"]+"/"+row["cell"]
        counts.setdefault(key,{"attempts":0,"accepted":0})
        counts[key]["attempts"]+=1; counts[key]["accepted"]+=int(row["quality"]["accepted"])
    required_cells={j["condition"]["id"] for j in jobs if j["split"]=="train"}
    deficient=[cell for cell in sorted(required_cells) if counts["train/"+cell]["accepted"]<minimum_train_per_cell]
    dataset={"schema_version":1,"source":"simulation_expert","episodes":accepted,
             "all_attempts":len(rows),"rejected":len(rows)-len(accepted),"cell_counts":counts,
             "deficient_train_cells":deficient,
             "spatial_split":"shared cells, disjoint reset seeds; not spatial holdout",
             "learner_features":["observation.images.cam_top","observation.images.cam_side","observation.state","action"],
             "privileged_state":"expert planning and diagnostic log only"}
    if not (run/"dataset.json").exists(): write_json(run/"dataset.json",dataset)
    elif read_json(run/"dataset.json")!=dataset: raise ValueError("Stored dataset differs from accepted receipts")
    if not (run/"train_statistics.json").exists(): write_json(run/"train_statistics.json",train_statistics(accepted))
    gate=verify_collection(run)
    unchanged=resource_fingerprint()==identity["resources"] and code_fingerprint()==identity["code"]
    current_directories=snapshot_input_dirs()
    changed=sorted(p for p in set(input_directories)|set(current_directories)
                   if input_directories.get(p)!=current_directories.get(p))
    write_json(run/("input_audit_"+uuid.uuid4().hex+".json"),
               {"input_and_code_hashes_unchanged":unchanged,"input_directory_changes":changed})
    if not unchanged or changed: raise ValueError("Input/code drift during expert collection")
    if not (run/"gate.json").exists(): write_json(run/"gate.json",gate)
    have_splits={r["split"] for r in accepted}
    ready=bool(accepted) and not deficient and {"train","validation","test"}<=have_splits
    result={"status":"COMPLETE","attempted":len(rows),"accepted":len(accepted),
            "dataset":str(run/"dataset.json"),"training_ready":ready,
            "deficient_train_cells":deficient,"learnability_validated":False,
            "dataset_sha256":file_hash(run/"dataset.json")}
    if not (run/"terminal.json").exists(): write_json(run/"terminal.json",result)
    return result

class ExpertDataset:
    """Torch-compatible map dataset. Normalization is delegated to training processors."""
    def __init__(self,manifest,split="train",n_obs_steps=1,horizon=16):
        if n_obs_steps not in (1,2) or not 1<=horizon<=64: raise ValueError("Unsupported learner time window")
        self.rows=[r for r in read_json(inside(ROOT,manifest))["episodes"] if r["split"]==split]
        if not self.rows: raise ValueError("No accepted episodes in requested split")
        for r in self.rows:
            if not verify_episode(r)["accepted"]: raise ValueError("Rejected trajectory in training manifest")
        self.obs=n_obs_steps; self.horizon=horizon
        self.index=[(ep,t) for ep,r in enumerate(self.rows) for t in range(r["frames"])]
        self.cache_id=None; self.cache=None
    def __len__(self): return len(self.index)
    def __getitem__(self,index):
        import torch
        ep,t=self.index[index]; row=self.rows[ep]; n=row["frames"]
        if self.cache_id!=ep:
            with np.load(row["path"],allow_pickle=False) as a:
                self.cache={k:a[k] for k in ("cam_top","cam_side","joint_state","action_xy")}
            self.cache_id=ep
        obs_idx=np.clip(np.arange(t+1-self.obs,t+1),0,n-1)
        action_idx=np.arange(t+1-self.obs,t+1-self.obs+self.horizon)
        sample={f"observation.images.{k}":torch.from_numpy(self.cache[k][obs_idx].transpose(0,3,1,2).copy()).float()/255
                for k in ("cam_top","cam_side")}
        sample["observation.state"]=torch.from_numpy(self.cache["joint_state"][obs_idx].copy()).float()
        sample["action"]=torch.from_numpy(self.cache["action_xy"][np.clip(action_idx,0,n-1)].copy()).float()
        sample["action_is_pad"]=torch.from_numpy((action_idx<0)|(action_idx>=n))
        if self.obs==1:
            for key in list(sample):
                if key.startswith("observation."): sample[key]=sample[key][0]
        return sample

def development_probe(run,seed=41000,condition_id="home",seconds=120,capture_rgb=True):
    world=ExpertWorld(); c=expert_config(); c["max_seconds"]=seconds
    cond=next(x for x in conditions() if x["id"]==condition_id)
    job={"condition":cond,"seed":seed,"split":"development"}
    run=inside(ROOT,run)
    try:
        trace,meta,gate=generate_episode(world,job,c,capture_rgb)
        row=save_episode(run,job,trace,meta,gate,c)
        write_json(run/"result.json",{"quality":gate,"metadata":meta,"artifact":row["path"]})
        print({"quality":gate,"metadata":{k:v for k,v in meta.items() if k!="plans"}},flush=True)
        return row
    finally: world.close()



def collection_config():
    return {"schema_version":1,"expert":expert_config(),
            "train_per_condition":4,"home_train_count":24,
            "validation_per_condition":1,"test_per_condition":1,
            "hours":24.,"minimum_train_per_cell":1}

def collection_jobs(spec):
    if set(spec)!=set(collection_config()) or spec["schema_version"]!=1: raise ValueError("collection schema")
    validate_expert_config(spec["expert"])
    if not 0<spec["hours"]<=168: raise ValueError("collection hours")
    for key in ("train_per_condition","home_train_count","validation_per_condition","test_per_condition","minimum_train_per_cell"):
        if type(spec[key]) is not int or not 1<=spec[key]<100: raise ValueError(key)
    if spec["home_train_count"]<spec["train_per_condition"]: raise ValueError("home pool too small")
    rows=[]
    for split,base,count in (("train",42000,spec["train_per_condition"]),
                             ("validation",52000,spec["validation_per_condition"]),
                             ("test",62000,spec["test_per_condition"])):
        for i,condition in enumerate(conditions()):
            n=spec["home_train_count"] if split=="train" and condition["id"]=="home" else count
            for j in range(n): rows.append({"condition":condition,"seed":base+i*100+j,"split":split})
    return rows

def verify_collection(run):
    run=inside(ROOT,run); manifest=read_json(run/"manifest.json")
    expected={digest(j):j for j in manifest["jobs"]}
    receipts=list((run/"receipts").glob("*.json"))
    if {p.stem for p in receipts}!=set(expected): raise ValueError("Missing or unexpected expert receipt")
    accepted=[]
    for p in sorted(receipts):
        row=read_json(p)
        job=expected[p.stem]
        if row["metadata"]["job"]!=job or row["id"]!=p.stem: raise ValueError("Expert job identity")
        if row["split"]!=job["split"] or row["condition"]!=job["condition"] or row["seed"]!=job["seed"]:
            raise ValueError("Expert top-level labels differ from job")
        if row["cell"]!=job["condition"]["id"] or row["source"]!="simulation_expert":
            raise ValueError("Expert source/cell mismatch")
        if row["expert_config"]!=manifest["config"]: raise ValueError("Expert config drift")
        if verify_episode(row)["accepted"]: accepted.append(row)
    ds=read_json(run/"dataset.json")
    if sorted(ds["episodes"],key=lambda r:r["id"])!=accepted: raise ValueError("Dataset is not exactly accepted receipts")
    if ds["all_attempts"]!=len(expected): raise ValueError("Attempt denominator")
    return {"verdict":"PASS","attempted":len(expected),"accepted":len(accepted),
            "learnability_validated":False}

def train_statistics(rows):
    totals={}; sums={}; squares={}; mins={}; maxs={}
    for row in rows:
        if row["split"]!="train": continue
        with np.load(row["path"],allow_pickle=False) as a:
            for name,key in (("observation.state","joint_state"),("action","action_xy")):
                x=a[key][:row["frames"]].astype(np.float64)
                totals[name]=totals.get(name,0)+len(x)
                sums[name]=sums.get(name,0)+x.sum(axis=0)
                squares[name]=squares.get(name,0)+(x*x).sum(axis=0)
                mins[name]=np.minimum(mins.get(name,np.full(x.shape[1],np.inf)),x.min(axis=0))
                maxs[name]=np.maximum(maxs.get(name,np.full(x.shape[1],-np.inf)),x.max(axis=0))
    return {k:{"count":totals[k],"mean":(sums[k]/totals[k]).tolist(),
               "std":np.sqrt(np.maximum(0,squares[k]/totals[k]-(sums[k]/totals[k])**2)).tolist(),
               "min":mins[k].tolist(),"max":maxs[k].tolist()} for k in totals}






def check_policy_input_contract(manifest,split="development"):
    """One forward loss per architecture, no optimizer or model save."""
    from .backend import RealBackend
    from .runtime import ProjectLock,require_idle
    result={}
    with ProjectLock():
        require_idle("cuda",0)
        backend=RealBackend("cuda")
        try:
            for variant,obs in (("act_a0",1),("diffusion",2)):
                backend.load(variant)
                dataset=ExpertDataset(manifest,split=split,n_obs_steps=obs,horizon=16)
                sample=dataset[0]
                batch={k:v.unsqueeze(0).to(backend.device) for k,v in sample.items()}
                policy,pre,post,ptype=backend.bundle
                # ACT's loss requires its VAE training branch, even for a no-gradient contract check.
                policy.train()
                with backend.torch.no_grad():
                    prepared=pre(batch)
                    loss,details=policy.forward(prepared)
                policy.eval()
                if not backend.torch.isfinite(loss): raise ValueError("Nonfinite student forward loss")
                result[ptype]={"loss_finite":True,"loss":float(loss.cpu()),
                               "input_shapes":{k:list(v.shape) for k,v in batch.items()},
                               "optimizer_steps":0,"weights_saved":False}
        finally: backend.close()
    return {"architectures":result,"learnability_validated":False,
            "meaning":"Input/forward compatibility only; not training convergence or success"}




def qualification_jobs():
    lookup={c["id"]:c for c in conditions()}
    return [{"condition":lookup[name],"seed":seed,"split":"development"}
            for name,seed in [("home",41000),("target_x_m0517",41001),
                              ("object_y_p040",41002),("joint_x_p040",41003)]]

def visual_check(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=read_json(inside(ROOT,run)/"dataset.json")["episodes"][:4]
    if not rows: return None
    fig,axes=plt.subplots(len(rows),3,figsize=(9,3*len(rows)),squeeze=False)
    for i,row in enumerate(rows):
        with np.load(row["path"],allow_pickle=False) as a:
            n=row["frames"]
            for j,t in enumerate((0,n//2,n)):
                axes[i,j].imshow(a["cam_top"][t]);axes[i,j].axis("off")
                axes[i,j].set_title(f'{row["cell"]} / t={t}')
    fig.tight_layout()
    p=inside(ROOT,run)/("frames_"+uuid.uuid4().hex+".png")
    fig.savefig(p,dpi=130);plt.close(fig)
    return str(p)





