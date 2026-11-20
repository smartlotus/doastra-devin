"""Record actual mainline CPU hardware and verify the restored environment."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import shutil

root = Path("/content/doastra_cli_20261020")
environment = json.loads((root / "env_attempt_cli_01/ENVIRONMENT_RESULT.json").read_text())
setup = json.loads((root / "SETUP_EXIT.json").read_text())
expected = {"torch": "2.10.0+cu128", "torchvision": "0.25.0+cu128", "lerobot": "0.4.4",
            "numpy": "2.2.6", "pillow": "11.3.0", "safetensors": "0.6.2"}
assert setup["exit_code"] == 0 and setup["formal_updates"] == 0
assert environment["versions"] == expected and environment["lerobot_sources"] == 316
assert environment["status"] == "ENVIRONMENT_IMPORT_PASS_NOT_TRAINING_QUALIFIED"
memory = {}
for line in Path("/proc/meminfo").read_text().splitlines():
    key, value = line.split(":", 1)
    if key in {"MemTotal", "MemAvailable"}:
        memory[key] = int(value.strip().split()[0]) * 1024
model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
              if line.startswith("model name")), None)
result = dict(status="PASS_CLI_MAINLINE_CPU_ENVIRONMENT_RESTORE_NOT_TRAINING_QUALIFIED",
              observed_at_utc=datetime.now(timezone.utc).isoformat(),
              session="pusht-mainline-env-cpu-20261020", cpu_model=model,
              logical_cpu_count=os.cpu_count(), memory_bytes=memory,
              disk_free_bytes=shutil.disk_usage(root).free,
              accelerator="NONE", environment=environment, setup=setup,
              formal_updates=0, physics_calls=0,
              other_project_runtime_controlled=False)
drive = Path("/content/drive/MyDrive/doastra_round2/mainline_pusht/environment")
drive.mkdir(parents=True, exist_ok=True)
for path in (root / "FINAL_VERIFICATION.json", drive / "CLI_RESTORE_VERIFICATION_20261020.json"):
    with path.open("x", encoding="utf8") as output:
        json.dump(result, output, indent=2)
assert json.loads((drive / "CLI_RESTORE_VERIFICATION_20261020.json").read_text()) == result
print(json.dumps(result, indent=2))
