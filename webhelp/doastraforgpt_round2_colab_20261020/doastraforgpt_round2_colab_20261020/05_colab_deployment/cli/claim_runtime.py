"""Name this existing VM and publish task ownership; no training or allocation."""
from pathlib import Path
import datetime
import json
import os
import socket
import subprocess
import uuid

LOCAL = Path("/content/doastra_round2")
DRIVE = Path("/content/drive/MyDrive/doastra_round2")
SESSION = "doastra-r2-b1-cubeplace-t4-20261020"
OWNER = "01a158e1-23f9-7570-80d0-b95fceef8c86"
probe = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=20).strip()
if probe != "Tesla T4" or not os.path.ismount("/content/drive"):
    raise RuntimeError("Expected existing T4 with mounted Drive")
value = dict(schema="doastra.colab.runtime-owner.v1", name=SESSION,
    display_name="Doastra | B1 CubePlace | T4 | recovery qualification",
    owner_chat=OWNER, endpoint="gpu-t4-s-kkb-ass1a1-33vskq9dz5vln",
    hostname_audit_only=socket.gethostname(), hardware=probe,
    observed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    phase="PREPARING_B1_REAL_DATA_QUALIFICATION",
    purpose="CubePlace base30; fixed two-process ACT recovery; 3 engineering updates, 300s cumulative cap",
    formal_training=False, mainline_cpu_session="doastra-cli-env-20261020",
    working_root=str(LOCAL), environment=str(LOCAL/"env_attempt_01"),
    controls="This chat owns this T4. Check active process/run receipts before any additional GPU work; do not restart/reset/remove files.")
for path in (LOCAL/"RUNTIME_OWNER.json", DRIVE/"runtime_registry"/(SESSION+".json")):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        previous = json.loads(path.read_text())
        if (previous.get("owner_chat"), previous.get("endpoint")) != (OWNER, value["endpoint"]):
            raise RuntimeError("A different owner is registered; preserve marker and inspect")
        temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
        with temporary.open("x") as f:
            json.dump(value, f, indent=2); f.flush(); os.fsync(f.fileno())
        os.replace(temporary, path)
    else:
        with path.open("x") as f:
            json.dump(value, f, indent=2); f.flush(); os.fsync(f.fileno())
    if json.loads(path.read_text()) != value:
        raise ValueError("Runtime naming/ownership readback mismatch")
print(json.dumps(value, indent=2))
