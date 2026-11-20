"""Explicit non-launching default CLI."""
import argparse
import datetime
import json
import sys
import uuid
from pathlib import Path
from .core import ROOT,inside,default_config,validate_config,read_json,write_json,digest
from .runtime import (check_runtime,resource_fingerprint,code_fingerprint,snapshot_input_dirs,
                      ProjectLock,require_idle,Paused)
from .campaign import execute_campaign

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=["init","status","stop","preflight","smoke","launch","verify","expert-probe","expert-init","expert-smoke","expert-collect","expert-verify","expert-data-check","expert-validate","tui","student-init","student-smoke","student-pilot","student-launch","student-verify"])
    ap.add_argument("--config",default=str(ROOT/"configs"/"research.json"))
    ap.add_argument("--run")
    ap.add_argument("--confirm",default="")
    ap.add_argument("--seed",type=int,default=41000)
    ap.add_argument("--condition",default="home")
    ap.add_argument("--seconds",type=float,default=120.)
    ap.add_argument("--snapshot",action="store_true")
    ap.add_argument("--demo",action="store_true")
    args=ap.parse_args()
    check_runtime()
    cfg_path=inside(ROOT,args.config)
    if args.command=="tui":
        from .tui import run
        return run(snapshot_only=args.snapshot,demo=args.demo)
    if args.command=="init":
        write_json(cfg_path,default_config())
        print(f"Configuration created: {cfg_path}; no campaign launched."); return 0
    if args.command=="stop":
        marker=ROOT/"STOP"
        if not marker.exists(): marker.write_text("Stop at next episode boundary. Remove explicitly before resume.",encoding="utf-8")
        print(marker); return 0
    if args.command=="status":
        terms=sorted((ROOT/"runs").glob("*/terminal.json"))
        states=sorted((ROOT/"runs").glob("*/status.json"))
        print(json.dumps({"ready_config":cfg_path.exists(),"launch_requires":"--confirm LAUNCH",
                          "completed_runs":[str(p.parent) for p in terms],
                          "attention_runs":[str(p.parent) for p in states if not (p.parent/"terminal.json").exists()]},indent=2))
        return 0
    if args.command=="launch" and args.confirm!="LAUNCH":
        raise ValueError("Launch not authorized by command; require --confirm LAUNCH after user instruction")
    if args.command in ("expert-init","expert-smoke","expert-collect","expert-verify","expert-data-check","expert-validate"):
        from .expert_cli import dispatch
        return dispatch(args)
    if args.command=="expert-probe":
        if not 0<args.seconds<=240: raise ValueError("Development probe seconds must be <=240")
        from .expert_data import development_probe
        with ProjectLock():
            require_idle("cuda",0)
            run=ROOT/"runs"/("expert_probe_"+uuid.uuid4().hex)
            development_probe(run,args.seed,args.condition,args.seconds)
            print(f"RUN={run}")
        return 0
    if args.command.startswith("student-"):
        from .student_suite import dispatch
        return dispatch(args)
    cfg=validate_config(read_json(cfg_path))
    if args.command=="verify":
        from .campaign import verify_complete
        if not args.run: raise ValueError("--run required")
        run=inside(ROOT,args.run)
        gate=verify_complete(run)
        print(json.dumps(gate,indent=2))
        return 0 if gate["verdict"]=="PASS" else 4
    print("Checking source fingerprints (read-only)...",flush=True)
    resources=resource_fingerprint()
    identity={"config":cfg,"resources":resources,"code":code_fingerprint(),"backend":"real",
              "scope":"nano" if args.command=="smoke" else "campaign"}
    if cfg.get("expert_collection") is not None:
        expert_spec=read_json(inside(ROOT,cfg["expert_collection"]))
        from .expert_data import collection_jobs
        collection_jobs(expert_spec)
        identity["expert_spec_hash"]=digest(expert_spec)
    if args.command=="preflight":
        require_idle(cfg["device"],0)
        out=ROOT/"reports"/("preflight_"+uuid.uuid4().hex+".json")
        write_json(out,{"identity":identity,"status":"INPUTS_VERIFIED",
                        "launch_performed":False,"formal_counts":{"baseline":240,"scan":1520,"mechanism_new":520}})
        print(out); return 0
    prefix="smoke" if args.command=="smoke" else "campaign"
    run=inside(ROOT,args.run) if args.run else ROOT/"runs"/(prefix+"_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8])
    with ProjectLock(run=run):
        require_idle(cfg["device"],0 if args.command=="smoke" else cfg["gpu_wait_minutes"])
        before=snapshot_input_dirs()
        from .backend import RealBackend
        backend=None
        audited=False
        def audit():
            nonlocal audited
            if audited: return
            if backend is not None: backend.close()
            after=snapshot_input_dirs()
            changes=sorted(p for p in set(before)|set(after) if before.get(p)!=after.get(p))
            unchanged=resource_fingerprint()==resources
            code_unchanged=code_fingerprint()==identity["code"]
            audit_data={"input_hashes_unchanged":unchanged,"code_unchanged":code_unchanged,
                   "watched_input_directory_changes":changes,
                   "coverage":"checkpoint files, dataset metadata, XML assets, env source; not whole source tree"}
            audit_path=run/("isolation_"+uuid.uuid4().hex+".json")
            write_json(audit_path,audit_data)
            audited=True
            if changes or not unchanged or not code_unchanged:
                raise RuntimeError(f"Source/code drift or write detected; inspect {audit_path}")
        try:
            backend=RealBackend(cfg["device"],expected=resources)
            print(f"RUN={run}",flush=True)
            result=execute_campaign(run,cfg,identity,backend,nano_only=args.command=="smoke",final_check=audit)
        finally:
            audit()
        print(json.dumps(result,indent=2)); return 0

if __name__=="__main__":
    try: sys.exit(main())
    except Paused as e: print(f"PAUSED: {e}",file=sys.stderr); sys.exit(3)
    except (ValueError,FileNotFoundError) as e: print(f"CONTRACT: {e}",file=sys.stderr); sys.exit(2)
    except KeyboardInterrupt: print("Interrupted; committed episodes retained.",file=sys.stderr); sys.exit(3)
    except Exception:
        import traceback
        traceback.print_exc(); sys.exit(4)




















