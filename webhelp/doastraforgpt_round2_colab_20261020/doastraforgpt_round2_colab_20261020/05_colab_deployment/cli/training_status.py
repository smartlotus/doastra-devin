"""Observe the exact dispatched base30 process; never start or stop it."""
from pathlib import Path
import json
import subprocess
import psutil
base=Path("/content/doastra_round2")
dispatch=json.loads((base/"B1_TRAIN_DISPATCH.json").read_text())
try:
    process=psutil.Process(dispatch["pid"])
    alive=process.create_time()==dispatch["create_time"] and dispatch["worker"] in process.cmdline()
    proc_status=process.status() if alive else "IDENTITY_MISMATCH"
except psutil.NoSuchProcess:
    alive=False;proc_status="EXITED"
status=json.loads((base/"B1_TRAIN_STATUS.json").read_text()) if (base/"B1_TRAIN_STATUS.json").exists() else None
log=Path(dispatch["log"])
probe=subprocess.run(["nvidia-smi","--query-gpu=name,memory.used,utilization.gpu","--format=csv,noheader"],capture_output=True,text=True,timeout=20)
print(json.dumps(dict(dispatch=dispatch,process_alive_exact_identity=alive,process_status=proc_status,
    training_status=status,gpu=probe.stdout.strip(),log_tail=log.read_text(errors="replace")[-5000:] if log.is_file() else None),indent=2))
