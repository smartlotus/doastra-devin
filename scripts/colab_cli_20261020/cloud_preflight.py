"""Read-only cloud inventory; no model construction, updates or simulation."""
from pathlib import Path
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

destination = Path("/content/doastra_cli_20261020")
destination.mkdir(parents=True, exist_ok=True)
result = {
    "status": "RUNTIME_INVENTORY_ONLY",
    "observed_at_utc": datetime.now(timezone.utc).isoformat(),
    "python": sys.version,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "local_disk_free_bytes": shutil.disk_usage("/content").free,
    "formal_updates": 0,
    "physics_calls": 0,
    "versions": {},
}
for name in ("torch", "torchvision", "numpy", "lerobot"):
    try:
        result["versions"][name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        result["versions"][name] = None
if shutil.which("nvidia-smi"):
    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=15,
    )
    result["gpu_inventory"] = probe.stdout.strip()
    result["gpu_probe_exit_code"] = probe.returncode
else:
    result["gpu_inventory"] = None
drive = Path("/content/drive/MyDrive")
result["drive_mounted"] = drive.is_dir()
result["drive_free_bytes"] = shutil.disk_usage(drive).free if drive.is_dir() else None
with (destination / "PREFLIGHT.json").open("x", encoding="utf8") as stream:
    json.dump(result, stream, indent=2)
print(json.dumps(result, indent=2))
