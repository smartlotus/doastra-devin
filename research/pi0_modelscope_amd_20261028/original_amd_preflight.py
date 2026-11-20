#!/usr/bin/env python3
"""Read-only environment preflight for ModelScope AMD GPU notebook.
Does not install packages, download models, or start training.
"""
import json, os, platform, shutil, subprocess, sys, time, traceback
from pathlib import Path

def run_cmd(cmd, timeout=15):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"command": cmd, "returncode": p.returncode,
                "stdout": p.stdout[-12000:], "stderr": p.stderr[-6000:]}
    except Exception as e:
        return {"command": cmd, "error": repr(e)}

result = {
    "timestamp_unix": time.time(),
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "uname": platform.uname()._asdict(),
    "cwd": os.getcwd(),
    "disk": {},
    "commands": {},
    "python_packages": {},
    "torch": {},
    "jax": {},
}
try:
    st = os.statvfs(".")
    result["disk"] = {
        "cwd_free_bytes": st.f_bavail * st.f_frsize,
        "cwd_total_bytes": st.f_blocks * st.f_frsize
    }
except Exception as e:
    result["disk_error"] = repr(e)

for name, cmd in {
    "rocminfo": ["bash", "-lc", "rocminfo"],
    "rocm_smi": ["bash", "-lc", "rocm-smi"],
    "nvidia_smi": ["bash", "-lc", "nvidia-smi"],
    "lspci_gpu": ["bash", "-lc", "lspci | grep -Ei 'vga|display|3d controller'"],
    "pip_freeze_head": [sys.executable, "-m", "pip", "freeze"],
}.items():
    out = run_cmd(cmd, timeout=30 if name == "pip_freeze_head" else 15)
    if name == "pip_freeze_head" and "stdout" in out:
        out["stdout"] = "\n".join(out["stdout"].splitlines()[:250])
    result["commands"][name] = out

try:
    import torch
    result["torch"] = {
        "version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_is_available_api": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "devices": []
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            d = torch.cuda.get_device_properties(i)
            result["torch"]["devices"].append({
                "index": i, "name": d.name,
                "total_memory_bytes": getattr(d, "total_memory", None),
                "major": getattr(d, "major", None),
                "minor": getattr(d, "minor", None)
            })
        # Tiny operation only; no model load.
        x = torch.randn((256, 256), device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        result["torch"]["tiny_matmul"] = {
            "shape": list(y.shape), "finite": bool(torch.isfinite(y).all().item())
        }
except Exception:
    result["torch_error"] = traceback.format_exc()[-12000:]

try:
    import jax
    result["jax"] = {
        "version": jax.__version__,
        "backend": jax.default_backend(),
        "devices": [str(d) for d in jax.devices()]
    }
except Exception:
    result["jax_error"] = traceback.format_exc()[-12000:]

out_path = Path("amd_preflight_result.json")
out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
print(f"\nSaved: {out_path.resolve()}")
