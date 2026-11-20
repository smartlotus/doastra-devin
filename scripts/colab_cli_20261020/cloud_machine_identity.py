"""Label only the current PushT CPU VM and its own persistent namespace."""
from pathlib import Path
from datetime import datetime, timezone
import json
import socket

root = Path("/content/doastra_cli_20261020")
verification = json.loads((root / "FINAL_VERIFICATION.json").read_text())
assert verification["status"] == "PASS_CLI_MAINLINE_CPU_ENVIRONMENT_RESTORE_NOT_TRAINING_QUALIFIED"
identity = dict(
    machine_name="pusht-mainline-env-cpu-20261020",
    display_name="PushT mainline - environment preparation - CPU - 2026-10-20",
    previous_cli_alias="doastra-cli-env-20261020",
    role="PUSHT_MAINLINE_ENVIRONMENT_PREPARATION_ONLY",
    owner="PushT mainline CLI executor",
    task="PushT round2 24/96 ACT preparation; no formal training started",
    current_phase="ENVIRONMENT_RESTORED_AND_VERIFIED",
    cloud_hostname=socket.gethostname(),
    resource=dict(accelerator="NONE", logical_cpu_count=verification["logical_cpu_count"],
                  total_ram_bytes=verification["memory_bytes"]["MemTotal"]),
    runtime_root=str(root),
    isolated_python=str(root / "env_attempt_cli_01/venv/bin/python"),
    persistent_output="MyDrive/doastra_round2/mainline_pusht/environment",
    scope="PushT mainline only; do not use for CubePlace/CubeLift/Can/SmolVLA",
    other_project_runtime_controlled=False,
    formal_updates=0,
    observed_at_utc=datetime.now(timezone.utc).isoformat(),
)
for path in (Path("/content/PUSHT_MAINLINE_MACHINE.json"), root / "MACHINE_IDENTITY.json",
             Path("/content/drive/MyDrive/doastra_round2/mainline_pusht/environment/CPU_MACHINE_IDENTITY_20261020.json")):
    with path.open("x", encoding="utf8") as output:
        json.dump(identity, output, indent=2)
print(json.dumps(identity, indent=2))
