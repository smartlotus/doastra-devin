"""Preflight a user-connected Colab T4 against the accepted B-line Drive assets."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from uuid import uuid4


def file_proof(path, expected_bytes):
    if path.stat().st_size != expected_bytes:
        raise ValueError(f"Wrong length for {path.name}")
    with path.open("rb") as stream:
        digest = sha256()
        consumed = 0
        while chunk := stream.read(1024 * 1024):
            consumed += len(chunk)
            if consumed > expected_bytes:
                raise ValueError(f"Source grew while reading {path.name}")
            digest.update(chunk)
    return dict(bytes=consumed, sha256=digest.hexdigest())


def inspect(assets, folder, scratch):
    import torch

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The existing B runtime uses Linux x86_64")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise RuntimeError("Connect an available T4 runtime for this preflight")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=8,
    ).strip().splitlines()
    probe = torch.arange(8, device="cuda:0", dtype=torch.int32)
    if (probe * probe).sum().item() != 140:
        raise RuntimeError("CUDA arithmetic check failed")
    free = shutil.disk_usage(scratch).free
    if free < assets["min_free_bytes"]:
        raise RuntimeError("Runtime scratch is below the existing B contract capacity")
    verified = []
    for archive in assets["archives"]:
        name = archive["name"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Expected an exact flat archive name")
        proof = file_proof(folder / name, archive["bytes"])
        if proof != {key: archive[key] for key in ("bytes", "sha256")}:
            raise ValueError(f"Original Drive bytes differ for {archive['role']}")
        verified.append(dict(role=archive["role"], name=name, **proof))
    return dict(status="COLAB_T4_AND_MOUNTED_INPUT_CHECKS_PASS", observed_utc=datetime.now(timezone.utc).isoformat(),
                gpu=gpu, torch_version=torch.__version__, torch_cuda=torch.version.cuda,
                python=platform.python_version(), original_wheel_abi_matches=sys.version_info[:2] == (3, 13),
                scratch_free_bytes=free, verified_archives=verified, cuda_test_value=140,
                native_policy_queries=0, physics_controls=0, optimizer_updates=0)


def write_probe(folder, result):
    path = folder / f"COLAB_AB_B_PREFLIGHT_{uuid4().hex}.json"
    body = (json.dumps(result, indent=2) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(body)
    expected = dict(bytes=len(body), sha256=sha256(body).hexdigest())
    if file_proof(path, len(body)) != expected:
        raise RuntimeError("Drive mount readback differs")
    return dict(name=path.name, mount_readback=expected, independent_drive_readback="PENDING")
