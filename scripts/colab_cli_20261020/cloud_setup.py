"""Restore the verified round2 environment into the own PushT VM, without rebuilding."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path("/content/doastra_cli_20261020")
ARCHIVE = ROOT / "round2_environment_a5c17671aff06ea2.tar"
SHA256 = "68b79db1c8a320455e0bcbeda9cda874eed0870b92b40c3a24162aa7f0c9a0b8"
PAYLOAD = ROOT / "payload"
WORK = ROOT / "env_attempt_cli_01"
DRIVE = Path("/content/drive/MyDrive/doastra_round2/mainline_pusht/environment")
SAVED_ARCHIVE = Path("/content/drive/MyDrive/doastra_round2/environment/linux_cp313_33fd64f0cedd5373_461a04f0.tar")
SAVED_SHA256 = "2827b64e9e1a98e5fdc84c198ede4e617e2e61e396893cbbdcaa98a3b20b8b7f"
SAVED_BYTES = 4531578880


def main():
    if sys.platform != "linux" or sys.version_info[:2] != (3, 13) or platform_machine() != "x86_64":
        raise RuntimeError("Existing environment candidate requires Linux x86_64 CPython 3.13; record a revision before installing on another platform.")
    if not Path("/content/drive/MyDrive").is_dir():
        raise RuntimeError("Mount your own Drive with colab drivemount before deployment.")
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Environment payload SHA256 mismatch")
    if PAYLOAD.exists() or WORK.exists():
        raise FileExistsError("This environment attempt already exists; inspect it rather than automatically retrying.")
    if not SAVED_ARCHIVE.is_file() or SAVED_ARCHIVE.stat().st_size != SAVED_BYTES:
        raise RuntimeError("The separately verified Drive environment archive is missing or changed; do not rebuild automatically.")
    if shutil.disk_usage(ROOT).free < 16 * 1024**3:
        raise RuntimeError("At least 16 GiB of local free space required before wheel preparation.")
    with tarfile.open(ARCHIVE) as archive:
        members = archive.getmembers()
        names = set()
        for member in members:
            name = PurePosixPath(member.name)
            if (not member.isfile() or name.is_absolute() or ".." in name.parts
                    or "\\" in member.name or ":" in member.name or member.name in names):
                raise ValueError("Unexpected environment archive member")
            names.add(member.name)
        if len(members) > 1000 or sum(m.size for m in members) > 16 * 1024**2:
            raise ValueError("Environment source archive exceeds the frozen source-only scope")
        PAYLOAD.mkdir()
        for member in members:
            target = PAYLOAD.joinpath(*PurePosixPath(member.name).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    environment = dict(os.environ, PYTHONPATH=str(PAYLOAD), PYTHONDONTWRITEBYTECODE="1",
                       CUBLAS_WORKSPACE_CONFIG=":4096:8", PIP_CACHE_DIR=str(ROOT / "pip_cache"))
    started = time.monotonic()
    # Read the shared immutable archive only. Never modify another owner's VM,
    # environment, source directory or Drive outputs. Copy once to this VM's SSD.
    local_archive = ROOT / "verified_environment.tar"
    if local_archive.exists():
        raise FileExistsError("Local restore archive already exists; inspect the prior attempt.")
    print("Copying the verified 4.53 GB environment from Drive to the own CPU VM; no downloads/builds.", flush=True)
    shutil.copyfile(SAVED_ARCHIVE, local_archive)
    command = [sys.executable, "-B", "-m", "portable_unit.environment_setup",
               "--payload", str(PAYLOAD), "--work", str(WORK),
               "--drive-output", str(DRIVE), "--mode", "restore",
               "--archive", str(local_archive), "--sha256", SAVED_SHA256]
    # The frozen setup module applies its own per-subprocess time and disk bounds.
    completed = subprocess.run(command, env=environment, check=False)
    result = dict(status="ENVIRONMENT_SETUP_EXIT", exit_code=completed.returncode,
                  elapsed_seconds=time.monotonic()-started, formal_updates=0,
                  payload_sha256=SHA256, work=str(WORK), mode="restore_existing_environment",
                  environment_archive_sha256=SAVED_SHA256)
    with (ROOT / "SETUP_EXIT.json").open("x", encoding="utf8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2))
    if completed.returncode:
        raise RuntimeError("Environment setup failed; preserve its logs, no automatic retry.")


def platform_machine():
    import platform
    return platform.machine()


if __name__ == "__main__":
    main()
