"""Resume only a clean paused exact standalone training, preserving its budget."""
from pathlib import Path
import json,os,subprocess,time,uuid,psutil
base=Path("/content/doastra_round2")
dispatch_path=base/"B1_TRAIN_DISPATCH.json"
dispatch=json.loads(dispatch_path.read_text())
try:
    old=psutil.Process(dispatch["pid"])
    if old.create_time()==dispatch["create_time"] and old.status()!=psutil.STATUS_ZOMBIE:
        raise RuntimeError("The original training process is still alive")
except psutil.NoSuchProcess:pass
run=Path(dispatch["run"])
if run.name!="b1_linux_base30_seed886101_20261020_v1":raise ValueError("Unexpected run")
status=json.loads((run/"STATUS.json").read_text())
if status["event"]!="PAUSED" or (run/"TERMINAL.json").exists():
    raise ValueError("Only clean PAUSED training may resume; no failed/unknown/closed retry")
if (run/"OWNER.json").exists() or (base/"GPU_TRAIN_OWNER.json").exists():
    raise RuntimeError("Existing owner/lease; inspect without deleting")
checkpoint=Path(status["checkpoint"])
if checkpoint.parent.resolve()!=(run/"checkpoints").resolve():raise ValueError("Checkpoint is not from this run")
receipt=json.loads(checkpoint.read_text())
if receipt["status"]!="COMMITTED" or receipt["identity"]!=dispatch["contract_id"] or receipt["step"]!=status["step"]:
    raise ValueError("Paused generation does not match current run boundary")
log=Path(dispatch["log"]).with_name("RESUME_"+uuid.uuid4().hex[:12]+".log")
root=base/"b1_input_4c43f70967fbad01"
env=dict(os.environ,PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE="1",CUBLAS_WORKSPACE_CONFIG=":4096:8",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1")
with log.open("x") as out:
    child=subprocess.Popen([str(base/"env_attempt_01/venv/bin/python"),"-B",dispatch["worker"],
        "--contract",dispatch["contract"],"--mode","resume","--checkpoint",str(checkpoint)],
        cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
value=dict(dispatch,pid=child.pid,create_time=psutil.Process(child.pid).create_time(),log=str(log),
           status="RESUME_DISPATCHED_NOT_YET_ACCEPTED",paused_checkpoint=str(checkpoint))
temp=dispatch_path.with_name(dispatch_path.name+"."+uuid.uuid4().hex+".tmp")
temp.write_text(json.dumps(value,indent=2));os.replace(temp,dispatch_path)
print(json.dumps(value,indent=2))
