"""Install the six acquisition077 wheels into a separate offline overlay."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INV = ROOT / "reports/b1_second_task_20261028/smol_acquisition076/INVENTORY.json"
ACQ = ROOT / ".runtime/smol_acquisition077/wheels"
OUT = ROOT / "reports/b1_second_task_20261029/smol_install078"
RUNTIME = ROOT / ".runtime/smol_install078"
TARGET = RUNTIME / "site_extra"
TMP = RUNTIME / "tmp"
FLOOR = 3_500_000_000
MAX_EXTRA = 100_000_000


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def free() -> int:
    return shutil.disk_usage(ROOT.anchor).free


def write(name: str, value: object) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if RUNTIME.exists() or OUT.exists():
        raise SystemExit("write-once target already exists; no retry")
    inv = json.loads(INV.read_text(encoding="utf-8"))
    rows = inv["remaining_six"]
    wheels = [ACQ / row["filename"] for row in rows]
    before = free()
    write("CONTRACT.json", {"stage": "smol_install078", "overlay": True, "source": "smol_acquisition077", "wheel_count": len(wheels), "floor_bytes": FLOOR, "max_extra_bytes": MAX_EXTRA, "offline": True, "global_environment_mutation": False, "model_probe": False})
    if before < FLOOR + MAX_EXTRA:
        write("RESULT.json", {"status": "SPACE_STOP", "free_before": before, "required_bytes": FLOOR + MAX_EXTRA})
        return 2
    for row, wheel in zip(rows, wheels):
        if not wheel.is_file() or wheel.stat().st_size != row["size"] or sha(wheel) != row["sha256"]:
            write("RESULT.json", {"status": "INPUT_HASH_FAILURE", "path": str(wheel)})
            return 3
    TARGET.mkdir(parents=True)
    TMP.mkdir(parents=True)
    env = os.environ.copy()
    env.update({"PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONNOUSERSITE": "1", "TMP": str(TMP), "TEMP": str(TMP)})
    command = [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile", "--target", str(TARGET)] + [str(w) for w in wheels]
    p = subprocess.run(command, env=env, text=True, capture_output=True, timeout=180, check=False)
    after = free()
    logical = sum(x.stat().st_size for x in TARGET.rglob("*") if x.is_file())
    result = {"status": "INSTALL_OK" if p.returncode == 0 else "INSTALL_FAILED", "returncode": p.returncode, "free_before": before, "free_after": after, "free_delta": after - before, "target_logical_bytes": logical, "command": command, "stdout_tail": p.stdout[-4000:], "stderr_tail": p.stderr[-4000:], "missing_wheels_remaining": 0, "model_probe": False, "training": False}
    if after < FLOOR or logical > MAX_EXTRA:
        result["status"] = "SPACE_STOP_CLEANED"
        shutil.rmtree(RUNTIME, ignore_errors=True)
        result["free_after_cleanup"] = free()
    write("RESULT.json", result)
    return 0 if result["status"] == "INSTALL_OK" else 4


if __name__ == "__main__":
    raise SystemExit(main())
