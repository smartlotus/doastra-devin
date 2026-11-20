"""Manual exact-run launch/STOP/resume; read-only status and TUI."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from research.skill_recovery import common, cycle_control
from . import config


def same_process(token):
    import psutil
    if not token: return False
    try: return abs(psutil.Process(int(token["pid"])).create_time()-float(token["created"]))<.01
    except psutil.NoSuchProcess: return False


def read(path):
    return common.read_json(path) if Path(path).exists() else {}


def status(run):
    run=Path(run)
    state=read(run/"PIPELINE_STATE.json")
    return dict(state,status=state.get("status","PREPARED_NOT_LAUNCHED"),
                owner_alive=common.owner_alive(run),dispatch_alive=same_process(read(run/"DISPATCH.json")),
                launcher_alive=same_process(state.get("pending_launcher")))


def snapshot(run):
    run=Path(run)
    s=status(run);b=read(run/"budget_ledger.json");hb=read(run/"heartbeat.json")
    age=time.time()-(run/"heartbeat.json").stat().st_mtime if (run/"heartbeat.json").exists() else None
    lines=["Synchronized visual replay / 同步视觉回放资格 — observation only",str(run),
           f"Status: {s['status']} | worker: {s['owner_alive']} | dispatcher: {s['dispatch_alive']}",
           f"Case: {hb.get('case_key','--')} | absolute step: {hb.get('episode_step','--')}",
           f"Committed controls: {sum(b.get('committed',{}).values())}/166 | elapsed: {b.get('spent_seconds',0):.1f}/1200 s",
           f"Heartbeat age: {round(age,1) if age is not None else 'UNKNOWN'} s (not a death verdict)"]
    for name,cap in config.CAPS.items():
        lines.append(f"{name} reserved: {b.get('used',{}).get(name,0)}/{cap}")
    lines.append("Pending batch: "+str(b.get("pending")))
    stop=(run/"STOP").exists() or (common.ROOT/"STOP").exists()
    lines.append("Pause: "+("requested; at most six actions/checkpoint" if stop and s["owner_alive"] else "STOP retained" if stop else "not requested"))
    if s.get("reason"): lines.append("Reason: "+s["reason"])
    lines.extend(["No search/trials, new roots, policy or training. No demonstration admission.",
                  "Q only closes monitor. No F/P/R/arrow control bindings."])
    from scripts.rbc_monitor import gpu_line
    lines.append(gpu_line())
    log=read(run/"DISPATCH.json").get("log")
    if log:lines.append("Log: "+log)
    return "\n".join(lines)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","check","launch","resume","pause","status","monitor","worker"])
    parser.add_argument("--authorization-source")
    parser.add_argument("--once",action="store_true")
    a=parser.parse_args(argv);run=config.RUN
    if a.action=="prepare":
        if config.DRAFT.exists() or config.FROZEN.exists():raise ValueError("retain prepared identity")
        c=config.build();config.validate(c)
        common.write_json(config.DRAFT,c)
        print(json.dumps(dict(status=c["status"],digest=c["digest"],caps=c["caps"])))
        return
    if a.action=="check":
        c=common.read_json(config.FROZEN if config.FROZEN.exists() else config.DRAFT)
        config.validate(c)
        print(json.dumps(dict(status="PASS_STATIC_CAPTURE_CONTRACT",digest=c["digest"],authorized=c["launch_authorized"])))
        return
    if a.action in ("status","monitor"):
        if a.action=="status": print(snapshot(run))
        else:
            from research.p1_closeout import monitor
            monitor.snapshot=lambda path:snapshot(Path(path))
            monitor.main(["--run",str(run)]+(["--once"] if a.once else []))
        return
    if a.action=="pause":
        if not (run/"MANIFEST.json").exists() or (run/"RESULT.json").exists():
            raise ValueError("no unfinished exact capture run; STOP not written")
        manifest=read(run/"MANIFEST.json")
        if manifest.get("task")!="synchronized-visual-capture":raise ValueError("foreign run")
        print(json.dumps(cycle_control.request_pause(run,note="Manual synchronized replay pause")))
        return
    if a.action=="worker":
        if not config.FROZEN.exists():raise ValueError("specific synchronized capture authorization absent")
        c=config.validate(common.read_json(config.FROZEN),authorized=True)
        from .worker import execute
        execute(c,resume=(run/"MANIFEST.json").exists())
        return
    if not a.authorization_source:
        raise ValueError("specific new synchronized capture human instruction required")
    if (common.ROOT/"STOP").exists():raise ValueError("global STOP retained")
    c=common.read_json(config.FROZEN if config.FROZEN.exists() else config.DRAFT)
    config.validate(c,authorized=config.FROZEN.exists())
    # This string records an actual user instruction; it is not authority for an agent.
    with common.worker_session(run/"control",stage="synchronized replay dispatch reservation"):
        s=status(run)
        if s["owner_alive"] or s["dispatch_alive"] or s["launcher_alive"]:
            raise ValueError("existing owner/dispatcher/launcher retained")
        if (run/"RESULT.json").exists():raise ValueError("completed capture stays closed")
        if a.action=="launch":
            if (run/"MANIFEST.json").exists() or (run/"PIPELINE_STATE.json").exists():
                raise ValueError("reserved run requires exact resume")
            if not config.FROZEN.exists():
                c.update(status="FROZEN_AUTHORIZED",launch_authorized=True,authorization_source=a.authorization_source)
                c["digest"]=config.digest({k:v for k,v in c.items() if k!="digest"})
                config.validate(c,authorized=True)
                common.write_json(config.FROZEN,c)
            common.write_json(run/"MANIFEST.json",dict(task="synchronized-visual-capture",contract_digest=c["digest"]))
        else:
            if not config.FROZEN.exists() or read(run/"MANIFEST.json")!=dict(task="synchronized-visual-capture",contract_digest=c["digest"]):
                raise ValueError("resume cannot create experiment or change identity")
            if s["status"] in ("BUDGET_EXHAUSTED","FAILED_TECHNICAL"):
                raise ValueError("closed budget/technical failure retained; no implicit retry")
            if (run/"STOP").exists() or (run/"PAUSE_REQUEST.json").exists():
                cycle_control.resume(run,note=a.authorization_source)
        import os,psutil
        common.write_json(run/"PIPELINE_STATE.json",dict(status="READY",contract_digest=c["digest"],
            pending_launcher=dict(pid=os.getpid(),created=psutil.Process().create_time())))
        stamp=time.time_ns();log=run/"logs"/f"capture-{stamp}.log"
        log.parent.mkdir(parents=True,exist_ok=True)
        request=run/f"DISPATCH_REQUEST_{stamp}.json"
        common.write_json(request,dict(module="research.synchronized_visual_capture.control",args=["worker"],log=str(log)))
        out=subprocess.run(["powershell.exe","-NoProfile","-ExecutionPolicy","Bypass","-File",
                            str(common.ROOT/"scripts/fte_detach.ps1"),"-Request",str(request)],
                           capture_output=True,text=True,check=True)
        pid=int(out.stdout.strip().splitlines()[-1])
        created=psutil.Process(pid).create_time()
        common.write_json(run/"DISPATCH.json",dict(pid=pid,created=created,log=str(log),request=str(request)))
        print(json.dumps(dict(status="DISPATCHED",pid=pid,created=created,run=str(run))))


if __name__=="__main__":
    main()
