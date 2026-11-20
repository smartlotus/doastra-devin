"""Real ACT optimizer training with complete, atomic checkpoints."""
import math,os,random,time,uuid,hashlib,traceback,gc,shutil
from pathlib import Path
import numpy as np
from .core import ROOT,inside,write_json,read_json,digest,file_hash,source_files
from .runtime import Paused,code_fingerprint,prepare_local_backbone
from .student_data import CachedDataset,SampleStream

def train_spec():
    return {"updates":5000,"microbatch":4,"accumulate":4,"lr":1e-4,"weight_decay":1e-6,
            "clip":10.,"warmup":500,"checkpoint_every":1000,"seed":101,"hours":8.,
            "initialization":"imagenet_backbone_random_policy","precision":"float32"}
def validate_train_spec(c):
    if set(c)!=set(train_spec()):raise ValueError("training spec keys")
    for k in ("updates","microbatch","accumulate","warmup","checkpoint_every"):
        if type(c[k]) is not int or c[k]<1:raise ValueError(k)
    if c["updates"]>40000 or c["microbatch"]>16 or c["accumulate"]>32:raise ValueError("training budget")
    if type(c["seed"]) is not int or c["seed"]<0:raise ValueError("seed")
    for k in ("lr","clip","hours"):
        if not math.isfinite(c[k]) or c[k]<=0:raise ValueError(k)
    if c["hours"]>168 or not 0<=c["weight_decay"]<1:raise ValueError("limits")
    if c["precision"]!="float32" or c["initialization"]!="imagenet_backbone_random_policy":
        raise ValueError("unsupported recipe")
    return c

def seed_all(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def rng_state():
    import torch
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state(),
            "cuda":torch.cuda.get_rng_state_all()}
def restore_rng(s):
    import torch
    random.setstate(s["python"]);np.random.set_state(s["numpy"]);torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])

def make_student(stats,c):
    import torch
    prepare_local_backbone()
    def deny(*args,**kwargs):raise RuntimeError("Training must use verified local backbone cache")
    torch.hub.download_url_to_file=deny
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.configs.policies import PreTrainedConfig
    cfg=PreTrainedConfig.from_pretrained(str(source_files()["act"]))
    cfg.device="cuda";cfg.use_amp=False;cfg.push_to_hub=False;cfg.pretrained_path=None
    cfg.n_action_steps=6;cfg.temporal_ensemble_coeff=None
    seed_all(c["seed"])
    policy=ACTPolicy(cfg).to("cuda").train()
    tensors={k:{stat:torch.tensor(value,dtype=torch.float32) for stat,value in values.items()} for k,values in stats.items()}
    pre,post=make_pre_post_processors(cfg,dataset_stats=tensors)
    optimizer=torch.optim.Adam(policy.parameters(),lr=c["lr"],weight_decay=c["weight_decay"])
    def multiplier(step):
        if step<c["warmup"]:return max(1,step)/c["warmup"]
        fraction=(step-c["warmup"])/max(1,c["updates"]-c["warmup"])
        return max(0.,.5*(1+math.cos(math.pi*min(1,fraction))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,multiplier)
    return policy,pre,post,optimizer,scheduler

def model_digest(policy):
    h=hashlib.sha256()
    for k,v in sorted(policy.state_dict().items()):
        h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def update(policy,pre,optimizer,scheduler,dataset,stream,c,augmentation=None):
    import torch
    policy.train();optimizer.zero_grad(set_to_none=True)
    total=0.;draws=[]
    for _ in range(c["accumulate"]):
        indices=stream.draw(c["microbatch"]);draws.extend(indices)
        # Training-only visual augmentation sits between the cached /255 CHW conversion and the
        # lerobot pre-processor, so it sees un-normalized images and never touches validation.
        batch=dataset.batch(indices,"cuda")
        if augmentation is not None:
            batch=_augment_batch(batch,augmentation)
        loss,details=policy.forward(batch)
        if not torch.isfinite(loss):raise FloatingPointError("nonfinite train loss")
        (loss/c["accumulate"]).backward();total+=float(loss.detach())/c["accumulate"]
    norm=torch.nn.utils.clip_grad_norm_(policy.parameters(),c["clip"],error_if_nonfinite=True)
    optimizer.step();scheduler.step()
    return {"loss":total,"grad_norm":float(norm),"batch_hash":digest(draws),"lr":scheduler.get_last_lr()[0]}

def _augment_batch(batch,augmentation):
    """Apply the training-only transform to the two camera tensors, leaving every other key.

    `augmentation` must expose apply_batch({camera: tensor}) -> {camera: tensor}, as
    research.generalization.visual_shift_training.TorchVisualShift does.
    """
    selected=[key for key in ("observation.images.cam_top","observation.images.cam_side") if key in batch]
    if not selected:return batch
    shifted=augmentation.apply_batch({name.split(".")[-1]:batch[name] for name in selected})
    if set(shifted)!=set(name.split(".")[-1] for name in selected):
        raise ValueError("augmentation changed the camera key set")
    out=dict(batch)
    for name in selected:
        out[name]=shifted[name.split(".")[-1]]
    return out

def validation_l1(policy,pre,dataset):
    import torch
    state=rng_state();policy.eval();errors=[]
    try:
        with torch.no_grad():
            for ep,r in enumerate(dataset.rows):
                idx=[(ep,int(t)) for t in np.linspace(0,r["frames"]-1,4)]
                batch=pre(dataset.batch(idx,"cuda"));prediction=policy.predict_action_chunk(batch)
                valid=(~batch["action_is_pad"]).unsqueeze(-1)
                error=((prediction-batch["action"]).abs()*valid).sum()/(valid.sum()*2)
                errors.append(float(error.cpu()))
        if not errors or not all(math.isfinite(v) for v in errors):raise ValueError("invalid validation loss")
        return float(np.mean(errors))
    finally:restore_rng(state);policy.train()

def verify_checkpoint(path):
    path=inside(ROOT,path);receipt=read_json(path/"checkpoint.json")
    required={"config.json","model.safetensors","training_state.pt","policy_preprocessor.json","policy_postprocessor.json"}
    if not required<=set(receipt["files"]):raise ValueError("Incomplete checkpoint receipt")
    for name,h in receipt["files"].items():
        if file_hash(inside(path,path/name))!=h:raise ValueError("Checkpoint corruption: "+name)
    return receipt

def save_checkpoint(run,step,policy,pre,post,optimizer,scheduler,stream,identity,elapsed,val,best,
                    augmentation=None):
    import torch
    target=inside(ROOT,run/"checkpoints"/f"step_{step:06d}")
    if target.exists():
        receipt=verify_checkpoint(target)
        if receipt["identity_hash"]!=digest(identity) or receipt["step"]!=step:raise ValueError("Checkpoint conflict")
        return target
    if shutil.disk_usage(ROOT).free<3*1024**3:raise Paused("Need at least 3 GiB free before checkpoint")
    tmp=inside(ROOT,target.parent/("_partial_"+uuid.uuid4().hex));tmp.mkdir(parents=True)
    policy.save_pretrained(tmp);pre.save_pretrained(tmp);post.save_pretrained(tmp)
    state={"step":step,"optimizer":optimizer.state_dict(),"scheduler":scheduler.state_dict(),
           "rng":rng_state(),"stream":stream.state(),"elapsed":elapsed,"validation_l1":val,
           "best":best,"identity_hash":digest(identity),"grad_scaler":None,
           # None for recipes without augmentation, so an unadorned run keeps its old state layout.
           "augmentation":augmentation.state() if augmentation is not None else None}
    torch.save(state,tmp/"training_state.pt")
    hashes={p.name:file_hash(p) for p in tmp.iterdir() if p.is_file()}
    write_json(tmp/"checkpoint.json",{"step":step,"identity_hash":digest(identity),"files":hashes,
                                    "validation_l1":val,"elapsed":elapsed})
    os.rename(inside(ROOT,tmp),target)
    return target

def restore_checkpoint(path,policy,optimizer,scheduler,stream,identity,augmentation=None):
    import torch
    from safetensors.torch import load_model
    receipt=verify_checkpoint(path)
    if receipt["identity_hash"]!=digest(identity):raise ValueError("Training identity changed")
    state=torch.load(path/"training_state.pt",map_location="cpu",weights_only=False)
    if state["identity_hash"]!=digest(identity) or state["step"]!=receipt["step"]:raise ValueError("Training state identity")
    load_model(policy,str(path/"model.safetensors"),strict=True,device="cuda")
    optimizer.load_state_dict(state["optimizer"]);scheduler.load_state_dict(state["scheduler"])
    stream.restore(state["stream"]);restore_rng(state["rng"]);policy.train()
    # A resumed augmented run must continue its offset sequence rather than restart it.
    stored=state.get("augmentation")
    if augmentation is not None:
        if stored is None:raise ValueError("Checkpoint has no augmentation state to resume")
        augmentation.restore(stored)
    elif stored is not None:raise ValueError("Resuming an augmented run without its augmentation")
    return state

def train(run,bundle,ids,c,drill=False,progress=None,validation_cells=None,augmentation=None,
          prefix_checkpoint=None,pause_at_prefix=False):
    import torch
    validate_train_spec(c);run=inside(ROOT,run);run.mkdir(parents=True,exist_ok=True)
    bundle=inside(ROOT,bundle);data=read_json(bundle)
    if any(i not in data["train_ids"] for i in ids):raise ValueError("Training split leakage")
    valid_ids=[i for i in data["validation_ids"] if validation_cells is None or data["catalog"][i]["cell"] in validation_cells]
    if not valid_ids:raise ValueError("No registered validation samples")
    # The augmentation block joins the training identity only when this run uses one, so an
    # unadorned run keeps exactly the identity it had before.
    # The augmentation block joins the training identity only when this run uses one, so an
    # unadorned run keeps exactly the identity it had before. The drill probe is deliberately not
    # part of the identity: it is a technical verification that may run inside the same logical
    # job (as the timing prefix does), so a probe and a plain run stay one resumable identity.
    identity={"recipe":c,"bundle_hash":file_hash(bundle),"ids":ids,"validation_ids":valid_ids,"code":code_fingerprint(),
              "template_config_hash":file_hash(source_files()["act"]/"config.json"),
              "backbone_hash":file_hash(ROOT/".runtime/cache/torch/hub/checkpoints/resnet18-f37072fd.pth")}
    if augmentation is not None:identity["augmentation"]=augmentation.identity()
    if (run/"manifest.json").exists():
        if read_json(run/"manifest.json")!=identity:raise ValueError("Training resume identity drift")
    else:write_json(run/"manifest.json",identity)
    if (run/"terminal.json").exists():
        result=read_json(run/"terminal.json");verify_checkpoint(Path(result["checkpoint"]));return result
    dataset=CachedDataset(bundle,ids);validation=CachedDataset(bundle,valid_ids)
    stream=SampleStream([r["frames"] for r in dataset.rows],c["seed"]+10000)
    if not torch.cuda.is_available():raise RuntimeError("CUDA required for registered student training")
    old_flags=(torch.are_deterministic_algorithms_enabled(),torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    policy=pre=post=optimizer=scheduler=None
    started=time.monotonic();step=0;elapsed_prior=0.;attempt=uuid.uuid4().hex
    best={"loss":float("inf"),"checkpoint":None}
    try:
        policy,pre,post,optimizer,scheduler=make_student(data["stats"],c)
        if (run/"train_state.json").exists():
            pointer=read_json(run/"train_state.json")
            state=restore_checkpoint(Path(pointer["checkpoint"]),policy,optimizer,scheduler,stream,identity,augmentation)
            elapsed_record=read_json(run/"elapsed.json").get("seconds",0.) if (run/"elapsed.json").exists() else 0.
            step=state["step"];elapsed_prior=max(state["elapsed"],pointer.get("elapsed",0),elapsed_record)
            best=state["best"]
        else:
            val=validation_l1(policy,pre,validation)
            initial=run/"checkpoints/step_000000"
            best={"loss":val,"checkpoint":str(initial)}
            save_checkpoint(run,0,policy,pre,post,optimizer,scheduler,stream,identity,0.,val,best,augmentation)
            write_json(run/"train_state.json",{"checkpoint":str(initial),"step":0,"elapsed":0.})
        logs=run/"logs";logs.mkdir(exist_ok=True)
        with (logs/(attempt+".jsonl")).open("x",encoding="utf8") as log:
            def emit(row):
                row.update(updates=step,total_updates=c["updates"],elapsed=elapsed_prior+time.monotonic()-started,
                           attempt=attempt,gpu_allocated_gib=torch.cuda.memory_allocated()/2**30)
                log.write(__import__("json").dumps(row)+"\n");log.flush()
                if step%10==0 or step==c["updates"]:
                    write_json(run/"heartbeat.json",dict(row,status="RUNNING"),overwrite=True)
                    write_json(run/"elapsed.json",{"seconds":row["elapsed"]},overwrite=True)
                    if progress:progress(row)
                    print(f"train {run.name} update={step}/{c['updates']} loss={row['loss']:.5f}",flush=True)
            while step<c["updates"]:
                elapsed=elapsed_prior+time.monotonic()-started
                stopping=(ROOT/"STOP").exists() or elapsed>=c["hours"]*3600
                if stopping:
                    val=validation_l1(policy,pre,validation)
                    cp=save_checkpoint(run,step,policy,pre,post,optimizer,scheduler,stream,identity,elapsed,val,best,augmentation)
                    write_json(run/"train_state.json",{"checkpoint":str(cp),"step":step,"elapsed":elapsed},overwrite=True)
                    raise Paused("Training paused at optimizer boundary")
                row=update(policy,pre,optimizer,scheduler,dataset,stream,c,augmentation);step+=1;emit(row)
                # A charged timing prefix checkpoints at its own step even though it is not a
                # 1000-step milestone; the schedule, the milestones and the final-checkpoint
                # selection are untouched and c["updates"] keeps its full value.
                prefix_now=prefix_checkpoint is not None and step==prefix_checkpoint
                if step%c["checkpoint_every"]==0 or step==c["updates"] or prefix_now:
                    val=validation_l1(policy,pre,validation)
                    cp=run/"checkpoints"/f"step_{step:06d}"
                    if val<best["loss"]:best={"loss":val,"checkpoint":str(cp)}
                    save_checkpoint(run,step,policy,pre,post,optimizer,scheduler,stream,identity,
                                    elapsed_prior+time.monotonic()-started,val,best,augmentation)
                    write_json(run/"train_state.json",{"checkpoint":str(cp),"step":step,
                               "elapsed":elapsed_prior+time.monotonic()-started},overwrite=True)
                    if prefix_now:
                        write_json(run/"prefix_state.json",{"step":step,
                                   "checkpoint":str(cp),"total_updates":c["updates"],
                                   "elapsed":elapsed_prior+time.monotonic()-started,
                                   "resume_authority":"train_state.json",
                                   "note":"the drill probe below rolls back one update; the "
                                          "checkpoint at this step is the resume point",
                                   },overwrite=True)
                    if drill and step==100 and c["updates"]>100:
                        before=model_digest(policy)
                        reference=update(policy,pre,optimizer,scheduler,dataset,stream,c,augmentation)
                        expected=model_digest(policy)
                        restore_checkpoint(cp,policy,optimizer,scheduler,stream,identity,augmentation)
                        replay=update(policy,pre,optimizer,scheduler,dataset,stream,c,augmentation)
                        replay_hash=model_digest(policy)
                        verdict=expected==replay_hash and reference["batch_hash"]==replay["batch_hash"] and abs(reference["loss"]-replay["loss"])<1e-7
                        write_json(run/"resume_probe.json",{"passed":verdict,"reference_loss":reference["loss"],
                                   "restored_loss":replay["loss"],"weights_identical":expected==replay_hash,
                                   "parameters_changed":before!=expected,"extra_rolled_back_update":1,
                                   "augmentation_state_restored":augmentation is not None})
                        if not verdict or before==expected:raise ValueError("Resume equivalence check failed")
                        step+=1;emit(replay)
                if pause_at_prefix and prefix_now:
                    raise Paused("Timing prefix captured at update %d; resume continues the same "
                                 "5000-update schedule" % prefix_checkpoint)
        result={"status":"COMPLETE","updates":step,"checkpoint":best["checkpoint"],
                "last_checkpoint":str(cp),"validation_l1":best["loss"],
                "elapsed":elapsed_prior+time.monotonic()-started,"trained":True,
                "learnability_validated":False,"identity_hash":digest(identity)}
        write_json(run/"terminal.json",result)
        write_json(run/"heartbeat.json",dict(result,total_updates=c["updates"]),overwrite=True)
        return result
    except BaseException as exc:
        write_json(run/"elapsed.json",{"seconds":elapsed_prior+time.monotonic()-started},overwrite=True)
        write_json(run/("failure_"+attempt+".json"),{"status":"PAUSED" if isinstance(exc,Paused) else "FAILED",
                   "step":step,"error":repr(exc),"traceback":traceback.format_exc()})
        write_json(run/"heartbeat.json",{"status":"PAUSED" if isinstance(exc,Paused) else "FAILED",
                   "updates":step,"total_updates":c["updates"],"error":repr(exc)},overwrite=True)
        raise
    finally:
        policy=pre=post=optimizer=scheduler=None
        gc.collect();torch.cuda.empty_cache()
        torch.use_deterministic_algorithms(old_flags[0]);torch.backends.cudnn.benchmark=old_flags[1];torch.backends.cudnn.deterministic=old_flags[2]










