"""Sequential automatic campaign. Formal launch is exposed only by CLI confirmation."""
import contextlib
import datetime
import threading
import time
import traceback
import uuid
from pathlib import Path
from .core import ROOT,inside,digest,write_json,read_json,atomic_bytes,write_csv
from .workflow import jobs_for,run_jobs,verify_records,load_record,choose_confirmation
from .runtime import Paused,validate_demo_manifest
from .analysis import report_stage,diagnostics,paired_table

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def verify_identity(run,identity):
    manifest=read_json(Path(run)/"manifest.json")
    if manifest["identity"]!=identity: raise ValueError("Resume rejected: config/code/resources/backend changed")

def _rows(path,jobs): return [load_record(path,j) for j in jobs]

def execute_campaign(run,config,identity,backend,root=ROOT,plots=True,nano_only=False,final_check=None):
    run=inside(root,run); run.mkdir(parents=True,exist_ok=True)
    if (run/"manifest.json").exists(): verify_identity(run,identity)
    else: write_json(run/"manifest.json",{"created":utc(),"identity":identity},root=root)
    if (run/"terminal.json").exists():
        gate=verify_complete(run)
        if gate["verdict"]!="PASS": raise ValueError(f"Completed run corrupted: {gate['errors']}")
        if final_check: final_check()
        return read_json(run/"terminal.json")
    attempt=uuid.uuid4().hex
    attempt_path=run/"attempts"/(attempt+".json")
    event={"attempt":attempt,"started":utc(),"stage":"starting","status":"RUNNING"}
    backend.progress_callback=lambda **values:event.update(values)
    signal=threading.Event(); timing={"started":None,"prior":0.,"path":None}
    timing_lock=threading.Lock()
    def heartbeat():
        while not signal.wait(15):
            try:
                write_json(run/"heartbeat.json",dict(event,updated=utc()),root=root,overwrite=True)
                with timing_lock:
                    if timing["path"] is not None:
                        write_json(timing["path"],{"elapsed_s":timing["prior"]+time.monotonic()-timing["started"]},
                                   root=root,overwrite=True)
            except Exception as error:
                # Propagate heartbeat/storage failures at the next episode boundary.
                event["heartbeat_error"]=str(error)
    thread=threading.Thread(target=heartbeat,daemon=True); thread.start()
    stages=["nano"] if nano_only else ["nano","baseline","scan","mechanism","confirmation"]
    summaries={}
    try:
        for stage in stages:
            event["stage"]=stage
            if hasattr(backend,"before_stage"): backend.before_stage(config)
            if stage=="baseline" and config.get("expert_collection") is not None:
                event["stage"]="expert_qualification"
                from .expert_data import collect,qualification_jobs
                expert_spec=read_json(inside(ROOT,config["expert_collection"]))
                if digest(expert_spec)!=identity.get("expert_spec_hash"):
                    raise ValueError("Expert specification changed after freeze")
                if identity["backend"]!="real": raise ValueError("Real expert qualification requires real backend")
                qualification=collect(run/"expert_qualification",qualification_jobs(),expert_spec["expert"],hours=1.)
                if qualification["accepted"]!=len(qualification_jobs()):
                    raise ValueError("Expert regression qualification failed; no formal scan launched")
                event["stage"]=stage
            if stage=="confirmation":
                selected_path=run/"confirmation_selection.json"
                if not selected_path.exists():
                    scan_jobs=read_json(run/"scan"/"jobs.json")
                    scan=_rows(run/"scan",scan_jobs)
                    selection=choose_confirmation(scan,config["tau"],config["confirmation"]["max_conditions"])
                    write_json(selected_path,{"conditions":selection,"selection_rule":config["confirmation_selection"],
                                             "source_jobs_hash":digest(scan_jobs),"frozen_before_confirmation":True},root=root)
                selected=read_json(selected_path)["conditions"]
            else: selected=None
            jobs=jobs_for(stage,config,selected)
            path=run/stage; path.mkdir(exist_ok=True)
            if (path/"jobs.json").exists():
                if read_json(path/"jobs.json")!=jobs: raise ValueError("Frozen job list drift")
            else: write_json(path/"jobs.json",jobs,root=root)
            if (path/"gate.json").exists():
                if verify_records(path,jobs)["verdict"]!="PASS": raise ValueError("Previously passed stage corrupted")
                continue
            clock=path/"elapsed.json"
            prior=read_json(clock)["elapsed_s"] if clock.exists() else 0.
            allowance=3600 if stage=="nano" else config[stage]["hours"]*3600
            if prior>=allowance: raise Paused(f"{stage}: cumulative budget exhausted")
            with timing_lock:
                timing.update(started=time.monotonic(),prior=prior,path=clock)
            def progress(job,rows):
                if event.get("heartbeat_error"): raise OSError(event["heartbeat_error"])
                event.update(key=job["key"],completed=len(rows),expected=len(jobs),
                             variant=job["variant"],condition=job["condition"]["id"],seed=job["seed"],
                             episode_steps=0,episode_limit=3 if stage=="nano" else config["max_steps"],episode_wall_s=0.)
                write_json(run/"heartbeat.json",dict(event,updated=utc()),root=root,overwrite=True)
                print(f'{stage}: {len(rows)}/{len(jobs)} {job["variant"]} {job["condition"]["id"]}',flush=True)
            try:
                rows=run_jobs(path,jobs,backend,3 if stage=="nano" else config["max_steps"],
                              allowance-prior,root=root,retries=config["retries"],progress=progress)
            finally:
                with timing_lock:
                    elapsed=prior+time.monotonic()-timing["started"]
                    timing["path"]=None
                    write_json(clock,{"elapsed_s":elapsed},root=root,overwrite=True)
            gate=verify_records(path,jobs)
            if gate["verdict"]!="PASS": raise ValueError(f"Stage verification failed: {gate}")
            analysis_path=path/("analysis_"+attempt)
            summaries[stage]=report_stage(analysis_path,rows,config["tau"],root,plots)
            if stage=="confirmation":
                pairs=paired_table(rows)
                eligible=[r for r in pairs if r["p_exact"] is not None]
                ordered=sorted(eligible,key=lambda r:r["p_exact"]); running=0.
                for i,r in enumerate(ordered):
                    running=max(running,min(1.,(len(ordered)-i)*r["p_exact"]))
                    r["p_holm"]=running
                write_csv(analysis_path/"paired_holm.csv",pairs,root=root)
            write_json(path/"gate.json",dict(gate,analysis=str(analysis_path.relative_to(run)),
                                             jobs_hash=digest(jobs),finished=utc()),root=root)
        if not nano_only:
            scan=_rows(run/"scan",read_json(run/"scan"/"jobs.json"))
            mechanism=_rows(run/"mechanism",read_json(run/"mechanism"/"jobs.json"))
            wanted={j["condition"]["id"] for j in read_json(run/"mechanism"/"jobs.json")}
            referenced=[r for r in scan if r["variant"]=="act_a2" and r["condition"] in wanted]
            diag_path=run/"diagnostics.json"
            if not diag_path.exists(): write_json(diag_path,diagnostics(scan),root=root)
            combined=run/"mechanism_combined"
            if not combined.exists():
                report_stage(combined,mechanism+referenced,config["tau"],root,plots)
                write_json(combined/"provenance.json",{"A2_referenced_from":"scan",
                           "rows":len(referenced),"not_additional_independent_samples":True},root=root)
            demo_path=config["data_manifest"]
            if config.get("expert_collection") is not None:
                event["stage"]="expert_collection"
                if identity["backend"]!="real": raise ValueError("Real expert collection cannot run under a fake backend")
                backend.close()
                from .expert_data import collection_jobs,collect
                expert_spec=read_json(inside(ROOT,config["expert_collection"]))
                if digest(expert_spec)!=identity.get("expert_spec_hash"):
                    raise ValueError("Expert specification changed after campaign freeze")
                generated=collect(run/"expert_collection",collection_jobs(expert_spec),expert_spec["expert"],
                                  hours=expert_spec["hours"],minimum_train_per_cell=expert_spec["minimum_train_per_cell"])
                demo_path=generated["dataset"]
            demo=validate_demo_manifest(demo_path)
            if not (run/"demo_resources.json").exists(): write_json(run/"demo_resources.json",demo,root=root)
            status="COMPLETE_WITH_RESOURCE_LIMITATION" if demo["status"]=="NOT_READY" else "COMPLETE"
        else:
            demo={"status":"NOT_CHECKED","training_started":False}; status="NANO_COMPLETE"
        reported_stages=stages
        if not nano_only and config.get("expert_collection") is not None:
            reported_stages=["nano","expert_qualification","baseline","scan","mechanism","confirmation","expert_collection"]
        result={"status":status,"finished":utc(),"stages":reported_stages,
                "scientific_status":"RESULTS_REQUIRE_INTERPRETATION" if not nano_only else "NOT_APPLICABLE",
                "new_demonstrations":demo["status"],"training_started":False,"hardware_started":False,
                "backend":identity["backend"],"attempt":attempt}
        if final_check: final_check()
        report=["# Workflow result","",f"Execution: {status}",f"Backend: {identity['backend']}",
                "","Completed stages: "+", ".join(reported_stages),
                "","No human demonstrations were fabricated. Training and hardware were not launched.",
                "The simulation-expert data source is explicitly labeled; learner inputs exclude privileged poses.",
                "Scientific claims are limited to frozen checkpoints, listed conditions and measured seeds.",
                "Use per-stage summary.csv/paired.csv and confirmation paired_holm.csv for evidence.",
                "Mechanism-combined A2 rows are explicit references to scan, not new rollouts.",
                "No continuous certified area or model-family superiority is claimed.",
                "","Next: inspect expert quality/coverage and validate student learnability before training claims."]
        if not (run/"FINAL_REPORT.md").exists():
            atomic_bytes(run/"FINAL_REPORT.md",("\n".join(report)+"\n").encode(),root=root)
        write_json(run/"terminal.json",result,root=root)
        event.update(status=status,finished=utc())
        write_json(attempt_path,event,root=root)
        return result
    except BaseException as error:
        event.update(status="PAUSED" if isinstance(error,Paused) else "FAILED",
                     finished=utc(),error=repr(error),traceback=traceback.format_exc())
        write_json(attempt_path,event,root=root)
        write_json(run/"status.json",event,root=root,overwrite=True)
        raise
    finally:
        signal.set(); thread.join(timeout=20)
        write_json(run/"heartbeat.json",event,root=root,overwrite=True)












def verify_complete(run):
    """Reconstruct expected stage jobs from frozen manifest, not files that happen to exist."""
    run=Path(run); errors=[]; stages={}
    try:
        manifest=read_json(run/"manifest.json"); identity=manifest["identity"]
        config=identity["config"]; terminal=read_json(run/"terminal.json")
        nano=terminal["status"]=="NANO_COMPLETE"
        expected_stages=["nano"] if nano else ["nano","baseline","scan","mechanism","confirmation"]
        if not nano and config.get("expert_collection") is not None:
            expected_stages=["nano","expert_qualification","baseline","scan","mechanism","confirmation","expert_collection"]
        if terminal["stages"]!=expected_stages: raise ValueError("Terminal stage list incomplete")
        for stage in expected_stages:
            if stage in ("expert_qualification","expert_collection"):
                from .expert_data import verify_collection
                stages[stage]=verify_collection(run/stage)
                continue
            selected=None
            if stage=="confirmation":
                selection=read_json(run/"confirmation_selection.json")
                scan_jobs=jobs_for("scan",config)
                scan=_rows(run/"scan",scan_jobs)
                selected=choose_confirmation(scan,config["tau"],config["confirmation"]["max_conditions"])
                if selected!=selection["conditions"] or selection["source_jobs_hash"]!=digest(scan_jobs):
                    raise ValueError("Confirmation selection drift")
            expected=jobs_for(stage,config,selected)
            path=run/stage
            if read_json(path/"jobs.json")!=expected: raise ValueError(f"{stage}: jobs differ from registered design")
            gate=read_json(path/"gate.json")
            if gate["jobs_hash"]!=digest(expected) or gate["verdict"]!="PASS":
                raise ValueError(f"{stage}: gate identity")
            observed=verify_records(path,expected); stages[stage]=observed
            if observed["verdict"]!="PASS": raise ValueError(f"{stage}: record verification failed")
            analysis=inside(run,run/gate["analysis"])
            if not (analysis/"summary.csv").is_file() or not (analysis/"report.md").is_file():
                raise ValueError(f"{stage}: analysis missing")
        if not (run/"FINAL_REPORT.md").is_file(): raise ValueError("Final report missing")
        if not nano:
            for name in ("demo_resources.json","diagnostics.json"):
                if not (run/name).is_file(): raise ValueError(f"{name} missing")
            if config.get("expert_collection") is not None:
                from .expert_data import verify_collection
                stages["expert_collection"]=verify_collection(run/"expert_collection")
    except (ValueError,OSError,KeyError,TypeError) as exc: errors.append(str(exc))
    return {"verdict":"FAIL" if errors else "PASS","errors":errors,"stages":stages}
















