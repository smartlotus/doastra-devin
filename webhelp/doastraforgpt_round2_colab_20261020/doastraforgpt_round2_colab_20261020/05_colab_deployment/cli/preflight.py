"""Read the existing VM's files, process ownership and capacity; no GPU kernels."""
from pathlib import Path
import datetime
import json
import os
import platform
import shutil
import subprocess
import sys
import psutil

work = Path("/content/doastra_round2/env_attempt_01")
drive = Path("/content/drive/MyDrive/doastra_round2")
result = dict(observed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
              status="READ_ONLY_PREFLIGHT", python=sys.version, platform=platform.platform(),
              work_exists=work.is_dir(), isolated_python=(work/"venv/bin/python").is_file(),
              drive_mounted=os.path.ismount("/content/drive"),
              local_free_bytes=shutil.disk_usage("/content").free,
              drive_free_bytes=shutil.disk_usage(drive).free if drive.is_dir() else None,
              processes=[])
path = work/"ENVIRONMENT_RESULT.json"
result["environment_result"] = json.loads(path.read_text()) if path.is_file() else None
for p in psutil.process_iter(["pid", "create_time", "cmdline"]):
    cmd = " ".join(p.info["cmdline"] or [])
    if "/content/doastra_round2" in cmd:
        result["processes"].append(dict(pid=p.pid, create_time=p.info["create_time"], cmdline=cmd[:600]))
probe = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=20)
result["gpu"] = probe.stdout.strip()
print(json.dumps(result, indent=2))
