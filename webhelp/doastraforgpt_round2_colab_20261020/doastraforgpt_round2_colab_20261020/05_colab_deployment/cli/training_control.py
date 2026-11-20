"""Request only the named independent training pause; no process termination."""
from pathlib import Path
import json
base=Path("/content/doastra_round2")
dispatch=json.loads((base/"B1_TRAIN_DISPATCH.json").read_text())
run=Path(dispatch["run"])
if run.name!="b1_linux_base30_seed886101_20261020_v1":raise ValueError("Unexpected run")
contract=json.loads((run/"CONTRACT.json").read_text())
if contract["contract_id"]!=dispatch["contract_id"]:raise ValueError("Run identity differs")
if (run/"TERMINAL.json").exists():
    print("Training already closed; no STOP created.")
else:
    (run/"STOP").touch(exist_ok=True)
    print("Pause requested for this training run; wait for PAUSED and COMMITTED checkpoint.")
