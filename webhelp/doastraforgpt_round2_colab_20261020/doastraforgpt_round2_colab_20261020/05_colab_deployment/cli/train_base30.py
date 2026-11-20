"""Independent Linux base30 training; never bypass the paired120 campaign gate."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import os
import signal
import time
import uuid


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract",type=Path,required=True)
    parser.add_argument("--mode",choices=("start","resume"),default="start")
    parser.add_argument("--checkpoint",type=Path)
    args=parser.parse_args()
    started=time.monotonic()
    from portable_unit.manifest import read,digest,sha,atomic,verify
    from portable_unit import state,checkpoint_store as store
    from portable_unit.environment import qualify_environment
    from cubeplace_unit import worker,model_backend as backend,vendor_model
    from cubeplace_unit.adapter import dataset,RECIPE
    c=read(args.contract)
    if c["contract_id"]!=digest({k:v for k,v in c.items() if k!="contract_id"}):raise ValueError("Training contract differs")
    if sha(Path(__file__))!=c["worker_sha256"]:raise ValueError("Training worker source drift")
    if c["recipe"]!=RECIPE or c["updates"]!=10000 or c["seed"]!=886101 or c["dose"]!=30:
        raise ValueError("Frozen independent base30 recipe differs")
    root=Path(c["input_root"]);run=Path(c["run"])
    if run.name!=c["run_name"] or c["paired_dose_comparison"] is not False:
        raise ValueError("Explicit independent training identity required")
    outer,data=worker.load_inputs(root,formal=False)
    if outer["contract_id"]!=c["input_contract"]:raise ValueError("Training input changed")
    platform=qualify_environment(root,outer)
    qualification=read(Path(c["qualification"]))
    if qualification["status"]!="PASS" or qualification["platform"]!=platform or qualification["basis"]!=worker.basis(outer,data):
        raise ValueError("Actual frozen input/platform recovery qualification missing")
    if not os.path.ismount("/content/drive"):raise RuntimeError("Drive mount missing")
    import torch,shutil
    free,_=torch.cuda.mem_get_info()
    if free<1024**3:raise RuntimeError("Insufficient VRAM")
    if c["wall_cap_s"]!=2400 or c["output_cap_bytes"]!=16*1024**3:raise ValueError("Fixed finite budget differs")
    if c["cu_rate_observed_aggregate"]*c["wall_cap_s"]/3600>c["max_cu_estimated"]:
        raise ValueError("Frozen account aggregate rate exceeds allotted compute estimate")
    if c["max_cu_estimated"]>c["cu_balance_observed"]*.75:raise ValueError("CU reserve unavailable")
    if args.mode=="start":
        if args.checkpoint is not None or run.exists():raise FileExistsError("Fresh run only; no automatic retry")
        run.mkdir(parents=True)
        atomic(run/"CONTRACT.json",c)
    elif read(run/"CONTRACT.json")!=c or read(run/"STATUS.json")["event"]!="PAUSED":
        raise ValueError("Exact clean PAUSED contract/run required")
    resume_status=read(run/"STATUS.json") if args.mode=="resume" else {}
    if (run/"TERMINAL.json").exists():raise ValueError("Closed independent training; no replay")
    identity=c["contract_id"]
    owner=dict(pid=os.getpid(),create_time=__import__("psutil").Process().create_time(),
               attempt=uuid.uuid4().hex,identity=identity,run=str(run))
    lease=Path("/content/doastra_round2/GPU_TRAIN_OWNER.json")
    atomic(lease,owner)
    try:atomic(run/"OWNER.json",owner)
    except BaseException:
        if read(lease)==owner:lease.unlink()
        raise
    attempt=run/"attempts"/owner["attempt"];attempt.mkdir(parents=True)
    status_path=Path("/content/doastra_round2/B1_TRAIN_STATUS.json")
    prior=0.;step=0;last=None;stop=False
    def elapsed():return prior+time.monotonic()-started
    def emit(event,**fields):
        row=dict(event=event,step=step,target=10000,seed=c["seed"],dose=30,run=str(run),
                 utc=time.time(),elapsed_s=elapsed(),attempt=owner["attempt"],formal_paired_campaign=False,**fields)
        with (attempt/"EVENTS.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n");f.flush()
        atomic(status_path,row,replace=True)
        atomic(run/"STATUS.json",row,replace=True)
        print(json.dumps(row),flush=True)
    def pause(signum,frame):
        nonlocal stop
        stop=True
    previous=signal.signal(signal.SIGINT,pause)
    def save(tag):
        nonlocal last
        if shutil.disk_usage(root).free<8*1024**3:raise RuntimeError("Local reserve unavailable")
        used=sum(p.stat().st_size for p in run.rglob("*") if p.is_file())
        if used+512*1024**2>c["output_cap_bytes"]:raise RuntimeError("Output reserve unavailable")
        local=root/"training_temp"/owner["attempt"]/(tag+".pt")
        value=backend.capsule(step,policy,opt,stream,identity,elapsed(),platform,data["stats"])
        state.save(local,value)
        receipt=store.commit(local,run/"checkpoints",dict(identity=identity,step=step,platform=platform,elapsed=elapsed()),last)
        last=str(receipt);local.unlink()
        store.prune(run/"checkpoints",identity,keep_steps=(0,2500,5000,10000))
        emit("CHECKPOINT_COMMITTED",checkpoint=last)
    try:
        emit("STARTED",purpose=c["question"])
        vendor_model.seed_all(c["seed"])
        spec=SimpleNamespace(**{k:RECIPE[k] for k in ("chunk_size","action_steps","dim_model","encoder_layers",
                                  "task_reference","control_memory","pretrained_backbone_weights")},device="cuda")
        policy=vendor_model.model(spec,128).float()
        opt=torch.optim.AdamW(policy.parameters(),lr=1e-4,weight_decay=1e-4)
        ds=dataset(root,data,dose=30);stream=backend.SamplingStream(ds,c["seed"])
        if args.mode=="resume":
            checkpoint=Path(args.checkpoint) if args.checkpoint else None
            if checkpoint is None or checkpoint.resolve().parent!=(run/"checkpoints").resolve():
                raise ValueError("Explicit own committed checkpoint required")
            value=worker.load_state(checkpoint,identity,platform)
            step=worker.restore(value,policy,opt,stream,identity,platform,data["stats"])
            prior=max(float(value["elapsed"]),float(resume_status.get("elapsed_s",0.)))
            last=str(checkpoint);del value
            (run/"STOP").unlink(missing_ok=True)
        else:save("initial0")
        last_save=time.monotonic()
        while step<10000:
            if stop or (run/"STOP").exists():
                save("paused_"+str(step));emit("PAUSED",checkpoint=last);return
            if elapsed()+30>=c["wall_cap_s"]:
                save("budget_"+str(step));emit("BUDGET_EXHAUSTED_INCOMPLETE",checkpoint=last)
                atomic(run/"TERMINAL.json",dict(status="BUDGET_EXHAUSTED_INCOMPLETE",step=step,checkpoint=last,elapsed_s=elapsed()))
                return
            metric=backend.update(policy,opt,ds,stream);step+=1
            with (attempt/"TRAINING.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps(dict(step=step,**metric),allow_nan=False)+"\n")
            if step%25==0:emit("TRAINING",metrics=metric,sampled_windows=step*4)
            if step%250==0 or time.monotonic()-last_save>=300:
                save("step_"+str(step));last_save=time.monotonic()
        save("fixed_final10000")
        result=dict(status="COMPLETE_FIXED_FINAL_BASE30_STANDALONE",step=step,checkpoint=last,
                    identity=identity,elapsed_s=elapsed(),sampled_windows=40000,
                    paired_dose_comparison=False,student_learning="NOT_EVALUATED",validation_selection=False)
        atomic(run/"RESULT.json",result);atomic(run/"TERMINAL.json",result)
        emit("COMPLETE_FIXED_FINAL",checkpoint=last)
    except BaseException as exc:
        emit("FAILED",error=repr(exc),last_checkpoint=last)
        atomic(attempt/"FAILURE.json",dict(error=repr(exc),step=step,last_checkpoint=last))
        raise
    finally:
        signal.signal(signal.SIGINT,previous)
        for path in (run/"OWNER.json",lease):
            if path.exists() and read(path)==owner:path.unlink()


if __name__=="__main__":main()
