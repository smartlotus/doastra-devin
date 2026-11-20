"""Seal small run evidence and verify retained Drive objects before release."""
from pathlib import Path
import datetime
import hashlib
import json
import os
import sys
import uuid
import zipfile

BASE=Path("/content/doastra_round2")
ROOT=BASE/"b1_input_4c43f70967fbad01"
sys.path.insert(0,str(ROOT))
from portable_unit.manifest import read,sha,atomic
from portable_unit.checkpoint_store import validate
dispatch=read(BASE/"B1_TRAIN_DISPATCH.json")
run=Path(dispatch["run"])
result=read(run/"RESULT.json")
if result!=read(run/"TERMINAL.json") or result["status"]!="COMPLETE_FIXED_FINAL_BASE30_STANDALONE":
    raise ValueError("Run has not reached its fixed final")
if (run/"OWNER.json").exists() or (BASE/"GPU_TRAIN_OWNER.json").exists():
    raise RuntimeError("Run still owned; do not finalize/release")
import psutil
try:
    old=psutil.Process(dispatch["pid"])
    if old.create_time()==dispatch["create_time"] and old.status()!=psutil.STATUS_ZOMBIE:
        raise RuntimeError("Exact training process is still active")
except psutil.NoSuchProcess:pass
export=read(BASE/"B1_INFERENCE_EXPORT.json")
if export["step"]!=10000 or export["training_contract"]!=result["identity"]:
    raise ValueError("Inference export/train identity differs")
if sha(Path(export["archive"]))!=export["sha256"]:raise ValueError("Drive inference readback differs")
retained=[]
for path in sorted((run/"checkpoints").glob("*.COMMITTED.json")):
    receipt,obj=validate(path,result["identity"])
    retained.append(dict(receipt=str(path),object=str(obj),step=receipt["step"],bytes=receipt["bytes"],sha256=receipt["sha256"]))
if not {0,2500,5000,10000}<={r["step"] for r in retained}:
    raise ValueError("Frozen milestone retention incomplete")
if result["checkpoint"] not in {r["receipt"] for r in retained}:raise ValueError("Selected final not retained")
events=[];updates=[]
for path in sorted((run/"attempts").glob("*/EVENTS.jsonl")):
    events += [json.loads(line) for line in path.read_text().splitlines()]
for path in sorted((run/"attempts").glob("*/TRAINING.jsonl")):
    updates += [json.loads(line) for line in path.read_text().splitlines()]
if [r["step"] for r in updates]!=list(range(1,10001)):
    raise ValueError("Actual update accounting differs from exact10000")
summary=dict(status="FIXED_FINAL10000_TRAINING_AND_RETAINED_DRIVE_OBJECTS_VERIFIED",run=str(run),
    training_contract=result["identity"],actual_optimizer_updates=len(updates),sampled_windows=result["sampled_windows"],
    elapsed_training_s=result["elapsed_s"],events=len(events),
    first_loss=updates[0]["loss"],last_loss=updates[-1]["loss"],
    retained_complete_generations=retained,retired_receipts=len(list((run/"checkpoints").glob("*.RETIRED.json"))),
    retention_policy="Frozen original two latest plus initial and2500/5000/10000; new cloud skill all-generation policy is not retroactively claimed",
    inference_export=export,optimizer_state_remains_in_drive=True,
    durability_level="DRIVE_MOUNT_READBACK_NOT_PROVIDER_OR_FRESH_VM_RESTORE",
    closed_loop_evaluation="NOT_RUN",student_learning="NOT_EVALUATED",paired_dose_comparison=False,
    observed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
index=run/"FINAL_EVIDENCE_INDEX.json"
atomic(index,summary)
archive=BASE/("B1_TRAIN_FINAL_EVIDENCE_"+uuid.uuid4().hex[:12]+".zip")
paths=[p for p in run.rglob("*") if p.is_file() and p.suffix in (".json",".jsonl")]
paths += [Path(dispatch["log"])]
if sum(p.stat().st_size for p in paths)>32*1024**2:raise ValueError("Small evidence cap exceeded")
with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED) as z:
    for path in paths:
        z.write(path,"run/"+path.relative_to(run).as_posix() if path.is_relative_to(run) else "logs/"+path.name)
    z.writestr("RUNTIME_OWNER.json",json.dumps(read(BASE/"RUNTIME_OWNER.json"),indent=2))
    z.writestr("INFERENCE_EXPORT_RECEIPT.json",json.dumps(export,indent=2))
receipt=dict(status="FINAL_TRAINING_EVIDENCE_ZIP_READY",archive=str(archive),bytes=archive.stat().st_size,
    sha256=sha(archive),summary=summary,release_allowed=True,
    scope="Release exact ownedT4 after small receipts downloaded; no freshVMrestore/independentproviderdurabilityclaim")
atomic(BASE/"B1_FINALIZATION.json",receipt)
print(json.dumps(receipt,indent=2))
