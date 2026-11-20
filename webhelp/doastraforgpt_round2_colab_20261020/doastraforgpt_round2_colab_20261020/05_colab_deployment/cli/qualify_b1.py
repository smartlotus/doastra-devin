"""One explicit foreground stage of the already frozen B1 qualification."""
from pathlib import Path
import json
import os
import signal
import subprocess
import time
import uuid
import datetime

MODE = os.environ.get("DOASTRA_B1_MODE", "status")
if MODE not in ("qualify-start", "qualify-resume", "status", "pause"):
    raise ValueError("Only fixed qualification/status; no formal training")
BASE=Path("/content/doastra_round2")
ROOT=BASE/"b1_input_4c43f70967fbad01"
DRIVE=Path("/content/drive/MyDrive/doastra_round2")
owner=json.loads((BASE/"RUNTIME_OWNER.json").read_text())
if owner["owner_chat"]!="01a158e1-23f9-7570-80d0-b95fceef8c86":
    raise ValueError("A different chat owns the VM")
manifest=json.loads((ROOT/"manifest.json").read_text())
if manifest["contract_id"]!="adf631e2e1f9cedf09ddf996e27ea95a1da2ca596b51d403e1d022f99539737c":
    raise ValueError("Wrong fixed qualification input")
RUN=DRIVE/"b1_qualification"/manifest["qualification"]["run_name"]
def publish_phase(phase):
    value=dict(owner,phase=phase,current_run=str(RUN),
               observed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    for path in (BASE/"RUNTIME_OWNER.json",DRIVE/"runtime_registry"/(owner["name"]+".json")):
        current=json.loads(path.read_text())
        if current["owner_chat"]!=owner["owner_chat"] or current["endpoint"]!=owner["endpoint"]:
            raise ValueError("Runtime owner changed")
        temp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
        with temp.open("x") as f:
            json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
def mirror(status):
    path=BASE/"B1_CLI_STATUS.json"
    value=dict(status,run=str(RUN),projection="Worker output/Drive STATUS mirror; observation only")
    temp=path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
    with temp.open("x") as f:json.dump(value,f,indent=2)
    os.replace(temp,path)
if MODE=="pause":
    if not (RUN/"RUN.json").is_file():raise ValueError("Unknown fixed qualification run")
    if (RUN/"TERMINAL.json").exists():
        print("Qualification is already closed; no STOP file created.")
    else:
        (RUN/"STOP").touch(exist_ok=True)
        print("Pause requested for exact B1 qualification; wait for saved incomplete closure.")
elif MODE=="status":
    if (RUN/"STATUS.json").is_file():mirror(json.loads((RUN/"STATUS.json").read_text()))
    print(json.dumps(dict(run=str(RUN),files={p.name:json.loads(p.read_text()) for p in RUN.glob("*.json")})))
else:
    if not os.path.ismount("/content/drive"):
        raise RuntimeError("Drive unavailable; do not start")
    if (RUN/"OWNER.json").exists() or (RUN/"TERMINAL.json").exists():
        raise RuntimeError("Existing owner/closed run; inspect instead of restarting")
    checkpoint=None
    if MODE=="qualify-resume":
        first=json.loads((RUN/"QUALIFICATION_STAGE1.json").read_text())
        checkpoint=Path(first["split_receipt"])
        if checkpoint.parent.resolve()!=(RUN/"checkpoints").resolve():
            raise ValueError("Exact run step1 COMMITTED receipt required")
    elif RUN.exists() and any(RUN.iterdir()):
        raise FileExistsError("Qualification has already been attempted; no automatic retry")
    logs=DRIVE/"b1_qualification_logs"
    logs.mkdir(parents=True,exist_ok=True)
    log=logs/(MODE+"_"+time.strftime("%Y%m%dT%H%M%S")+"_"+uuid.uuid4().hex[:8]+".log")
    args=[str(BASE/"env_attempt_01/venv/bin/python"),"-B","-m","cubeplace_unit.worker",
          "--root",str(ROOT),"--run",str(RUN),"--mode",MODE]
    if checkpoint is not None:args += ["--checkpoint",str(checkpoint)]
    env=dict(os.environ,PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE="1",
             CUBLAS_WORKSPACE_CONFIG=":4096:8",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1")
    env.pop("PYTHONHOME",None)
    publish_phase("RUNNING_B1_"+MODE.upper().replace("-","_"))
    print(json.dumps(dict(event="FIXED_QUALIFICATION_REQUEST",mode=MODE,run=str(RUN),log=str(log))),flush=True)
    with log.open("x",encoding="utf8") as out:
        process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,bufsize=1,start_new_session=True)
        try:
            for line in process.stdout:
                print(line,end="",flush=True);out.write(line);out.flush()
                try:
                    event=json.loads(line)
                    if isinstance(event,dict) and "event" in event:mirror(event)
                except json.JSONDecodeError:pass
        except KeyboardInterrupt:
            process.send_signal(signal.SIGINT)
            for line in process.stdout:
                print(line,end="",flush=True);out.write(line);out.flush()
        rc=process.wait()
    print(json.dumps(dict(event="QUALIFICATION_CHILD_EXIT",returncode=rc,run=str(RUN),log=str(log))),flush=True)
    final_status=json.loads((RUN/"STATUS.json").read_text()) if (RUN/"STATUS.json").exists() else {}
    mirror(final_status)
    publish_phase("B1_"+str(final_status.get("event","EXIT_WITHOUT_STATUS")))
    if rc:raise RuntimeError("Fixed qualification failed; preserve run/log and do not retry")
