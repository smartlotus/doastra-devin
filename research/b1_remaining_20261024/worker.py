"""Foreground CubePlace worker. Qualification is separate from the six formal models."""
import argparse
from pathlib import Path
import os
import signal
import shutil
import time
import uuid
from portable_unit.manifest import atomic,digest,inside,read,relative,sha,verify as verify_outer
from portable_unit import checkpoint_store as store
from portable_unit import state as common_state
from portable_unit.environment import qualify_environment
from .operational_budget import budget_check, require_model_scope, distinct_process
from research.b1_remaining_20261024.completed_prefix import scoped_order,validate_campaign
from .adapter import metadata,verify as verify_data,dataset,RECIPE
from . import model_backend as backend,vendor_model
from research.pusht_formal_act_20261024.portable_unit.access_boundary import update, ScopedStop
from research.b1_formal30_20261024.persistence import PersistenceUnknown, TIER
from research.pusht_formal_act_20261024.portable_unit.checkpoint_store import receipt_metadata
from research.b1_formal30_20261024.runtime import create as create_provider, verify_integration_sources

STAGE1="QUALIFICATION_STAGE1_SAVED"


def process_identity():
    import psutil
    return dict(pid=os.getpid(),created_epoch=psutil.Process().create_time(),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def load_inputs(root,formal=False):
    outer=verify_outer(root)
    verify_integration_sources(root,outer)
    if outer.get("line_id")!="branch1_cubeplace":raise ValueError("Not a CubePlace input")
    c=read(inside(root,outer["cubeplace_contract"]))
    metadata(c,formal=formal);verify_data(root,c,formal=formal)
    if sha(inside(root,"ORIGINAL_DATASET_RECEIPT.json"))!=c["parent_bundle_sha256"]:
        raise ValueError("Original dataset receipt bytes differ")
    chain=read(inside(root,outer["source_admission"]))
    byid={r["id"]:r for r in chain["units"]}
    if len(byid)!=len(chain["units"]) or set(byid)!={r["id"] for r in c["episodes"]}:
        raise ValueError("Original-to-portable source units differ")
    for row in c["episodes"]:
        record=byid[row["id"]]
        path=inside(root,"provenance/manifest_"+row["source_manifest_sha256"]+".json")
        receipt_path=inside(root,"provenance/episode_"+row["id"]+".json")
        if sha(path)!=row["source_manifest_sha256"] or sha(receipt_path)!=record["episode_receipt_sha256"]:
            raise ValueError("Exact source JSON readback differs")
        receipt=read(receipt_path);manifest=read(path)
        if (receipt["identity"],receipt["seed"],receipt["steps"],receipt["trace_sha256"],receipt["success"],receipt["error"])!=(
            manifest["identity_hash"],row["seed"],row["frames"],row["trace_sha256"],True,None):
            raise ValueError("Source receipt/portable row binding differs")
        if record["cached_features"]!=row["files"] or record["raw_trace_sha256"]!=row["trace_sha256"]:
            raise ValueError("Source-to-cache hash relation differs")
    index={r["relative_path"]:r["sha256"] for r in outer["assets"]}
    for package in (Path(__file__).parent,Path(common_state.__file__).parent):
        for p in package.glob("*.py"):
            if index.get(package.name+"/"+p.name)!=sha(p):
                raise ValueError("Executing source differs from frozen bundle")
    return outer,c


def basis(outer,c):
    ids=set(c["data"]["base30_ids"]+c["data"]["validation_ids"])
    code={a["relative_path"]:a["sha256"] for a in outer["assets"]
          if a["relative_path"].startswith(("portable_unit/","cubeplace_unit/"))}
    return digest(dict(recipe=c["recipe"],stats=c["stats"],fit_ids=c["data"]["fit_ids"],
                       base_and_validation=[r for r in c["episodes"] if r["id"] in ids],
                       code=code,runtime=outer["runtime"]))


def profile():
    import torch
    try:
        import resource
        ram=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    except ImportError:ram=None
    return dict(gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),cpu_peak_rss_bytes=ram)


def restore(value,policy,opt,stream,identity,platform,stats):
    if value["identity"]!=identity or value["platform"]!=platform or value["recipe"]!=RECIPE:
        raise ValueError("Checkpoint model/recipe/platform drift")
    if value["stats"]!=stats or value["scheduler"] is not None or value["scaler"] is not None:
        raise ValueError("Checkpoint statistics/precision differs")
    if value["sampled_windows"]!=value["step"]*4:raise ValueError("Incomplete sample accounting")
    policy.load_state_dict(value["model"],strict=True);opt.load_state_dict(value["optimizer"])
    stream.restore(value["sampler"]);vendor_model.restore_rng(value["rng"])
    actual=dict(model=policy.state_dict(),optimizer=opt.state_dict(),sampler=stream.state(),
                rng=vendor_model.rng_state())
    for key,v in actual.items():
        if common_state.fingerprint(v)!=common_state.fingerprint(value[key]):
            raise ValueError("Full state restore differs: "+key)
    return value["step"]


def load_state(path,identity,platform,checkpoints,run_manifest):
    import torch
    r=receipt_metadata(path,identity)
    obj=checkpoints.restore(path,run_manifest)
    value=torch.load(obj,map_location="cpu",weights_only=False)
    if r["platform"]!=platform or value["step"]!=r["step"]:
        raise ValueError("Receipt/runtime/cursor differs")
    return value


def work(root,run,mode,model_id=None,checkpoint=None,qualification=None,*,checkpoint_factory=None,boundary=None):
    if checkpoint_factory is None or boundary is None:
        raise ValueError('Actual B1 provider factory and renewable boundary required')
    if mode in ("train","qualify-start") and checkpoint is not None:
        raise ValueError("Fresh work cannot import a checkpoint")
    root,run=Path(root).resolve(),Path(run).resolve()
    started=time.monotonic()
    formal=mode in ("train","resume")
    outer,c=load_inputs(root,formal)
    platform=qualify_environment(root,outer)
    qbasis=basis(outer,c)
    if formal:
        if outer["status"]!="BUDGET_FROZEN":raise ValueError("Formal budget not frozen")
        budget_check(outer["budget"],6,10000)
        if outer["budget"].get("checkpoint_every_updates")!=1000:
            raise ValueError("Freeze the common1000-update all-generation cadence")
        require_model_scope(outer,model_id)
        e=c["experiment"];cid=e.get("campaign_id")
        if not cid or run.name!=cid:raise ValueError("Explicit frozen campaign directory required")
        q=read(qualification) if qualification is not None else {}
        if q.get("status")!="PASS" or q["basis"]!=qbasis or q["platform"]!=platform:
            raise ValueError("Actual same-platform CubePlace qualification required")
        item=next((v for v in e["model_order"] if v["id"]==model_id),None)
        if item is None:raise ValueError("Unknown formal model")
        if len(relative(model_id).parts)!=1:raise ValueError("Unsafe model ID")
        folder=run/"models"/model_id
        max_s=None
    else:
        fixed=outer["qualification"]
        if (fixed["seed"],fixed.get("measurement_target_seconds"),fixed["max_updates"],fixed["required_optimizer_calls"])!=(886102,300,200,3) or fixed.get("max_seconds") is not None:
            raise ValueError("Qualification budget/seed differs")
        if run.name!=fixed["run_name"]:
            raise ValueError("Qualification directory must match the frozen run name")
        item=dict(id="qualification",seed=886102,dose=30);folder=run
        max_s=None
    identity=digest(dict(basis=qbasis,item=item,run=run.name))
    if checkpoint is not None and Path(checkpoint).resolve().parent!=folder/"checkpoints":
        raise ValueError("Receipt must belong to the exact selected run")
    run.mkdir(parents=True,exist_ok=True)
    rootmeta=dict(outer_contract=outer["contract_id"],cubeplace_contract=c["contract_id"],
                  platform=platform,formal=formal)
    if not (run/"RUN.json").exists():
        if mode not in ("train","qualify-start") or any(run.iterdir()):
            raise ValueError("Fresh explicit empty run required")
        atomic(run/"RUN.json",rootmeta)
    elif read(run/"RUN.json")!=rootmeta:
        raise ValueError("Run identity drift")
    checkpoints=checkpoint_factory(dict(identity=identity,run=rootmeta),boundary)
    if (run/"TERMINAL.json").exists():raise ValueError("Closed run; no replay")
    previous=read(run/"STATUS.json") if (run/"STATUS.json").exists() else {}
    if mode=="qualify-start" and previous:raise ValueError("Qualification already started")
    if mode=="qualify-resume" and previous.get("event")!=STAGE1:
        raise ValueError("Exact clean qualification stage1 required")
    if mode=="resume" and (previous.get("event")!="PAUSED" or previous.get("model")!=model_id):
        raise ValueError("Exact clean PAUSED model required")
    campaign=read(run/"CAMPAIGN.json") if (run/"CAMPAIGN.json").exists() else dict(next_index=0,completed=[],spent={})
    if formal:
        order=scoped_order(root,outer,c)
        validate_campaign(campaign,order,mode)
        if campaign["next_index"]>=len(order) or order[campaign["next_index"]]!=item:
            raise ValueError("Frozen model order or completed-model guard")
        if mode=="train" and (folder/"RESULT.json").exists():
            raise ValueError("Model already complete")
        if mode=="train" and previous and previous.get("event")!="MODEL_COMPLETE":
            raise ValueError("Formal work has unresolved prior state")
    owner=dict(process_identity(),attempt=uuid.uuid4().hex,started_utc=time.time(),identity=identity)
    atomic(run/"OWNER.json",owner)
    attempt=run/"attempts"/owner["attempt"];attempt.mkdir(parents=True)
    stop=False
    def request_pause(signum,frame):
        nonlocal stop
        stop=True
    old_handler=signal.signal(signal.SIGINT,request_pause)
    prior=0.;step=0;last=None;history=[];save_times=[];saved_step=None;saved_utc=None;save=None
    def elapsed():return prior+time.monotonic()-started
    def emit(event,**fields):
        import json
        row=dict(event=event,model=item["id"],attempt=owner["attempt"],utc=time.time(),
                 drive_confirmed_step=saved_step,last_drive_commit_utc=saved_utc,last_committed_receipt=last)
        row.update(fields)
        with (attempt/"EVENTS.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n");f.flush()
        atomic(run/"STATUS.json",row,replace=True)
        print(json.dumps(row),flush=True)
    def cap():
        if step>(10000 if formal else 200):raise ValueError("Frozen optimizer update count exceeded")
    try:
        emit("STARTED",identity=identity,step=0)
        policy,opt=backend.construct(c,item["seed"],qualification=not formal)
        ds=dataset(root,c,dose=item["dose"])
        valid=dataset(root,c,partition="validation")
        stream=backend.SamplingStream(ds,item["seed"])
        initial=vendor_model.tensor_digest(policy)
        if checkpoint is not None:
            value=load_state(checkpoint,identity,platform,checkpoints,run/"RUN.json")
            step=restore(value,policy,opt,stream,identity,platform,c["stats"])
            prior=value["elapsed"];history=value.get("validation_history",[])
            if formal:prior=max(prior,float(previous.get("elapsed",0.)))
            last=str(checkpoint)
            if not formal:prior=max(prior,read(run/"QUALIFICATION_STAGE1.json")["elapsed"])
            elif step!=previous["step"]:raise ValueError("Resume must use the clean PAUSED boundary")
            del value
        elif mode in ("resume","qualify-resume"):
            raise ValueError("Explicit COMMITTED receipt required")
        if formal and mode=="resume":(run/"STOP").unlink(missing_ok=True)
        def save(tag):
            nonlocal last,saved_step,saved_utc
            start=time.monotonic()
            capacity=store.capacity_check(root,run,outer["budget"])
            reserve=capacity["reserve_bytes"]
            # Local capsule, destination copy and provider TAR coexist during save.
            peak=3*reserve+1024**2
            if (shutil.disk_usage(root).free<outer['budget']['min_free_bytes']+peak
                    or capacity['used_output_bytes']+peak>outer['budget']['max_output_bytes']):
                raise RuntimeError('Actual three-copy B1 checkpoint reserve unavailable')
            local=root/"local_checkpoints"/owner["attempt"]/(tag+".pt")
            value=backend.capsule(step,policy,opt,stream,identity,elapsed(),platform,c["stats"])
            value["validation_history"]=history
            common_state.save(local,value)
            if local.stat().st_size>reserve:raise RuntimeError("Capsule exceeds frozen temporary reserve")
            emit('CHECKPOINT_SYNC_STARTED',step=step,unconfirmed_generations=1,in_flight_bytes=local.stat().st_size)
            p=store.commit(local,folder/"checkpoints",dict(identity=identity,step=step,
                       platform=platform,elapsed=elapsed(),initial_tensor_identity=initial),last)
            proof=checkpoints.publish(p,run/"RUN.json")
            checkpoints.require(p,run/"RUN.json")
            last=str(p)
            saved_step=step;saved_utc=time.time()
            local.unlink()  # Only this attempt's readback-verified temporary, after Drive commit.
            sync_seconds=time.monotonic()-start
            save_times.append(sync_seconds)
            # All new cloud generations remain committed in Drive.
            emit("CHECKPOINT_COMMITTED",step=step,receipt=last,elapsed=elapsed(),
                 copy_readback_seconds=time.monotonic()-start,retention="ALL_COMMITTED_GENERATIONS",
                 durability=TIER,provider_file_id=proof['file_id'])
            if sync_seconds>outer['budget']['max_cloud_lag_seconds']:
                raise TimeoutError('Checkpoint synchronization exceeded frozen lag; no more updates')
            return p
        if not formal:
            def pause_qualification():
                if stop or (run/"STOP").exists() or (boundary.base/"STOP").exists():
                    save("qualification_paused_"+str(step))
                    atomic(run/"TERMINAL.json",dict(status="PAUSED_INCOMPLETE_QUALIFICATION",
                           step=step,checkpoint=last,elapsed=elapsed(),formal_updates=0))
                    emit("PAUSED_INCOMPLETE_QUALIFICATION",step=step,receipt=last)
                    return True
                return False
            if mode=="qualify-start":
                if pause_qualification():return
                save('qualification_initial0')
                cap();first=update(boundary,backend.update,policy,opt,ds,stream);step=1
                split=save("split_step1")
                if pause_qualification():return
                cap();second=update(boundary,backend.update,policy,opt,ds,stream);step=2
                expected=save("continuous_step2");cap()
                record=dict(status="AWAITING_SECOND_PROCESS",basis=qbasis,identity=identity,platform=platform,
                            first_process=process_identity(),split_receipt=str(split),expected_receipt=str(expected),
                            second_metrics=second,first_metrics=first,checkpoint_seconds_observed=save_times,
                            elapsed=elapsed(),actual_updates=2,profile=profile())
                atomic(run/"QUALIFICATION_STAGE1.json",record)
                emit(STAGE1,step=step,actual_updates=2,formal_updates=0)
                return
            record=read(run/"QUALIFICATION_STAGE1.json")
            distinct_process(record['first_process'],process_identity())
            if str(checkpoint)!=record["split_receipt"] or step!=1:
                raise ValueError("Second process must restore exact step1")
            if pause_qualification():return
            cap();metrics=update(boundary,backend.update,policy,opt,ds,stream);step=2
            expected=load_state(record["expected_receipt"],identity,platform,checkpoints,run/"RUN.json")
            actual=backend.capsule(step,policy,opt,stream,identity,elapsed(),platform,c["stats"])
            checks={k:common_state.fingerprint(actual[k])==common_state.fingerprint(expected[k])
                    for k in ("model","optimizer","sampler","rng","stats","recipe")}
            same_metrics=all(metrics[k]==record["second_metrics"][k] for k in metrics if k!="elapsed_s")
            if not all(checks.values()) or not same_metrics:raise ValueError("Full continuation differs")
            save("replayed_step2");cap()
            result=dict(status="PASS",basis=qbasis,platform=platform,checks=checks,metrics_identical=True,
                        first_process=record['first_process'],restored_process=process_identity(),
                        persistence='INDEPENDENT_PROCESS_COMPLETE_STATE_AND_NEXT_UPDATE_VERIFIED',
                        cross_VM_verified=record['first_process']['boot_id']!=process_identity()['boot_id'],
                        actual_optimizer_updates=3,formal_optimizer_updates=0,
                        seconds_per_update_observed=metrics["elapsed_s"],elapsed_s=elapsed(),
                        checkpoint_seconds_observed=record['checkpoint_seconds_observed']+save_times,
                        stage1_first_update_seconds=record['first_metrics']['elapsed_s'],
                        checkpoint=last,profile=profile())
            atomic(run/"QUALIFICATION.json",result);atomic(run/"TERMINAL.json",result)
            emit("QUALIFICATION_PASS",step=step,actual_updates=3,formal_updates=0)
            return
        if not checkpoint:
            history.append(dict(step=0,l1=vendor_model.validation(policy,valid,"cuda")))
            save("initial0")
        last_save=time.monotonic()
        while step<10000:
            if stop or (run/"STOP").exists() or (boundary.base/"STOP").exists():
                save("paused_"+str(step))
                campaign["spent"][item["id"]]=elapsed();atomic(run/"CAMPAIGN.json",campaign,replace=True)
                emit("PAUSED",step=step,receipt=last,elapsed=elapsed());return
            metrics=update(boundary,backend.update,policy,opt,ds,stream);step+=1
            emit("WORK_COMMITTED",step=step,metrics=metrics,sampled_windows=step*4,elapsed=elapsed())
            if step%outer["budget"]["checkpoint_every_updates"]==0 or step==10000:
                if step%outer["budget"]["checkpoint_every_updates"]==0 or step==10000:
                    history.append(dict(step=step,l1=vendor_model.validation(policy,valid,"cuda")))
                save("step_"+str(step));last_save=time.monotonic()
        cap()
        result=dict(status="COMPLETE_FIXED_FINAL",step=10000,checkpoint=last,identity=identity,
                    sampled_windows=40000,elapsed=elapsed(),validation_history=history,
                    student_learning="NOT_EVALUATED")
        atomic(folder/"RESULT.json",result)
        campaign["completed"].append(dict(model=item,checkpoint=last))
        campaign["next_index"]+=1;campaign["spent"][item["id"]]=elapsed()
        atomic(run/"CAMPAIGN.json",campaign,replace=True)
        if campaign["next_index"]==len(order):
            atomic(run/"TERMINAL.json",dict(status="CURRENT_SCOPE_FIXED_FINAL_COMPLETE_EVALUATION_NOT_RUN",
                   completed=campaign["completed"],elapsed=sum(campaign["spent"].values())))
        emit("MODEL_COMPLETE",step=10000,receipt=last,next_index=campaign["next_index"])
    except ScopedStop as stopped:
        if save is None:
            emit('STOP_BEFORE_STATE_READY',step=step,clean_resume_proven=False)
            raise
        try:
            save('boundary_paused_'+str(step))
        except BaseException as exc:
            emit('PERSISTENCE_UNKNOWN' if isinstance(exc,PersistenceUnknown) else 'FAILED',
                 step=step,error_type=type(exc).__name__,last_committed_receipt=last)
            raise
        if formal:
            campaign['spent'][item['id']]=elapsed();atomic(run/'CAMPAIGN.json',campaign,replace=True)
            emit('PAUSED' if getattr(stopped,'clean_resume',True) else 'PAUSED_EXCHANGE_UNRESOLVED',
                 step=step,receipt=last,elapsed=elapsed(),clean_resume_proven=getattr(stopped,'clean_resume',True))
        else:
            atomic(run/'TERMINAL.json',dict(status='PAUSED_INCOMPLETE_QUALIFICATION',step=step,
                   checkpoint=last,elapsed=elapsed(),formal_updates=0))
            emit('PAUSED_INCOMPLETE_QUALIFICATION',step=step,receipt=last)
    except BaseException as exc:
        event='PERSISTENCE_UNKNOWN' if isinstance(exc,PersistenceUnknown) else 'FAILED'
        emit(event,step=step,error_type=type(exc).__name__,last_committed_receipt=last,elapsed_lower_bound=elapsed())
        atomic(attempt/"FAILURE.json",dict(error_type=type(exc).__name__,step=step,last_committed_receipt=last))
        raise
    finally:
        signal.signal(signal.SIGINT,old_handler)
        if (run/"OWNER.json").exists() and read(run/"OWNER.json")==owner:(run/"OWNER.json").unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--run",type=Path,required=True)
    p.add_argument("--mode",choices=("qualify-start","qualify-resume","train","resume","status","pause"),required=True)
    p.add_argument("--model-id");p.add_argument("--checkpoint",type=Path);p.add_argument("--qualification",type=Path)
    a=p.parse_args()
    if a.mode=="status":
        import json
        print(json.dumps(read(a.run/"STATUS.json"),indent=2));return
    if a.mode=="pause":
        if not (a.run/"RUN.json").is_file():raise ValueError("Unknown run")
        (a.run/"STOP").touch();print("Pause requested; wait for PAUSED and a COMMITTED checkpoint.");return
    outer,_=load_inputs(a.root,a.mode in ('train','resume'))
    factory,boundary=create_provider(a.root,outer)
    work(a.root,a.run,a.mode,a.model_id,a.checkpoint,a.qualification,
         checkpoint_factory=factory,boundary=boundary)


if __name__=="__main__":main()

