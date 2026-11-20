"""Bounded offline installation of the already verified SmolVLA wheel subset.

This stage never downloads, never changes the interpreter environment, and never
claims that the incomplete dependency set is training-ready.  It writes a
fresh, disposable target under .runtime/smol_install077/site.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INVENTORY = ROOT / "reports/b1_second_task_20261028/smol_acquisition076/INVENTORY.json"
OUT = ROOT / "reports/b1_second_task_20261029/smol_install077"
RUNTIME = ROOT / ".runtime/smol_install077"
TARGET = RUNTIME / "site"
TMP = RUNTIME / "tmp"
FLOOR = 3_500_000_000  # keep a larger-than-project-floor reserve during install
MAX_EXTRA = 400_000_000
TIMEOUT = 300


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def free_bytes() -> int:
    return shutil.disk_usage(ROOT.anchor).free


def write(name: str, value: object) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    started = time.time()
    if TARGET.exists() or TMP.exists():
        raise SystemExit("write-once target already exists; no retry")
    manifest = json.loads(INVENTORY.read_text(encoding="utf-8"))
    rows = manifest["inherited15"] + manifest["new_verified"]
    wheel_paths = [ROOT / row["path"].replace("\\", "/") for row in rows]
    before = free_bytes()
    write("CONTRACT.json", {
        "stage": "smol_install077",
        "offline_only": True,
        "wheel_count": len(wheel_paths),
        "target": str(TARGET),
        "floor_bytes": FLOOR,
        "max_extra_bytes": MAX_EXTRA,
        "timeout_seconds": TIMEOUT,
        "missing_wheels": manifest["remaining_six"],
        "network": "disabled by --no-index and --no-deps",
        "global_environment_mutation": False,
        "started_epoch": started,
    })
    if before < FLOOR + MAX_EXTRA:
        write("RESULT.json", {"status": "SPACE_STOP", "free_before": before, "required": FLOOR + MAX_EXTRA})
        return 2
    for row, path in zip(rows, wheel_paths):
        if not path.is_file() or path.stat().st_size != row["bytes"] or sha256(path) != row["sha256"]:
            write("RESULT.json", {"status": "INPUT_HASH_FAILURE", "path": str(path)})
            return 3
    TARGET.mkdir(parents=True)
    TMP.mkdir(parents=True)
    env = os.environ.copy()
    env.update({"PIP_NO_INDEX": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONNOUSERSITE": "1", "TMP": str(TMP), "TEMP": str(TMP)})
    command = [sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile", "--target", str(TARGET)] + [str(path) for path in wheel_paths]
    try:
        completed = subprocess.run(command, env=env, text=True, capture_output=True, timeout=TIMEOUT, check=False)
        result = {"status": "INSTALL_OK" if completed.returncode == 0 else "INSTALL_FAILED", "returncode": completed.returncode, "free_before": before, "command": command, "stdout_tail": completed.stdout[-4000:], "stderr_tail": completed.stderr[-4000:]}
    except subprocess.TimeoutExpired as exc:
        result = {"status": "INSTALL_TIMEOUT", "free_before": before, "stdout_tail": str(exc.stdout)[-2000:], "stderr_tail": str(exc.stderr)[-2000:]}
    after = free_bytes()
    target_bytes = sum(path.stat().st_size for path in TARGET.rglob("*") if path.is_file())
    result.update({"free_after": after, "free_delta": after - before, "target_logical_bytes": target_bytes, "elapsed_seconds": time.time() - started, "missing_wheels_remain": len(manifest["remaining_six"])})
    # Never leave this disposable target below the reserve or above its budget.
    if after < FLOOR or target_bytes > MAX_EXTRA:
        result["status"] = "SPACE_STOP_CLEANED"
        shutil.rmtree(RUNTIME, ignore_errors=True)
        result["free_after_cleanup"] = free_bytes()
    write("RESULT.json", result)
    return 0 if result["status"] == "INSTALL_OK" else 4


if __name__ == "__main__":
    raise SystemExit(main())
