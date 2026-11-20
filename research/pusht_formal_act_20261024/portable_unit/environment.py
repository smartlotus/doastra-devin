"""Inventory and offline implementation identity; no implicit package installation."""
import importlib.metadata as md
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from .manifest import digest, inside, positive, sha


def fingerprint():
    import torch
    versions = {}
    for name in ("torch", "torchvision", "lerobot", "numpy", "safetensors", "pillow"):
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    if not torch.cuda.is_available():
        raise RuntimeError("A hosted CUDA runtime is required")
    result = dict(python=sys.version, platform=platform.platform(), versions=versions,
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                  devices=[dict(name=torch.cuda.get_device_name(i),
                    capability=list(torch.cuda.get_device_capability(i)),
                    bytes=torch.cuda.get_device_properties(i).total_memory) for i in range(torch.cuda.device_count())],
                  cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    result["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True, timeout=15).strip()
    return result


def qualify_environment(root, manifest):
    actual = fingerprint()
    expected = manifest["runtime"]["versions"]
    if not expected or any(actual["versions"].get(k) != v for k, v in expected.items()):
        raise ValueError("Installed versions differ from frozen Linux environment")
    import lerobot
    package = Path(lerobot.__file__).resolve().parent
    sources = manifest["runtime"]["lerobot_source_hashes"]
    if not sources:
        raise ValueError("Exact LeRobot source inventory required")
    actual_sources = {p.relative_to(package).as_posix():sha(p) for p in package.rglob("*.py")}
    if sources != actual_sources:
        raise ValueError("Complete LeRobot Python source inventory differs")
    for rel, expected_hash in sources.items():
        if sha(inside(package, rel)) != expected_hash:
            raise ValueError("LeRobot implementation differs: " + rel)
    minimum = positive(manifest["budget"]["min_free_bytes"], "min_free_bytes")
    if shutil.disk_usage(root).free < minimum:
        raise ValueError("Local disk reserve unavailable")
    if actual["cublas_workspace"] not in (":4096:8", ":16:8"):
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG before Python construction")
    return actual


def budget_check(budget, models, updates):
    if budget.get("policy_mode") == "NO_USER_CAP":
        from .runtime_policy import require_no_user_cap
        require_no_user_cap(budget)
        if models != 4 or updates != 5000:
            raise ValueError("Formal scientific count differs from four fixed5000 models")
        return dict(policy_mode="NO_USER_CAP", models=models, updates_per_model=updates)
    balance = positive(budget["cu_available_observed"], "cu_available_observed")
    rate = positive(budget["cu_per_hour_observed"], "cu_per_hour_observed")
    speed = positive(budget["seconds_per_update_observed"], "seconds_per_update_observed")
    overhead = positive(budget["prep_io_qualification_hours"], "prep_io_qualification_hours")
    cap = positive(budget["max_cu"], "max_cu")
    estimate = (models * updates * speed / 3600 + overhead) * rate
    if estimate > min(balance * .75, cap):
        raise ValueError("Full model estimate exceeds observed CU with 25% reserve")
    positive(budget["max_wall_seconds_per_model"], "max_wall_seconds_per_model")
    return dict(estimate_cu=estimate, cap_cu=cap, observed_balance=balance, reserve_fraction=.25)

