"""Check a fresh Colab T4 and independently readable B inputs without starting a policy."""
from hashlib import sha256
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time

import requests


def run(config, access_path):
    started = time.time()
    access_path = Path(access_path)
    token = access_path.read_text(encoding="ascii")
    access_path.unlink()
    if time.time() >= config["stop_new_work_epoch"]:
        raise TimeoutError("Preflight deadline")
    import torch

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Linux x86_64 required")
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "Tesla T4":
        raise RuntimeError("T4 was not visible to Torch")
    x = torch.arange(8, dtype=torch.int32, device="cuda:0")
    if (x*x).sum().item() != 140:
        raise RuntimeError("Accelerator arithmetic failed")
    disk = shutil.disk_usage("/content").free
    if disk < config["min_free_bytes"]:
        raise RuntimeError("Insufficient runtime disk")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                   "--format=csv,noheader,nounits"], text=True, timeout=8).strip()
    base = "https://www.googleapis.com/drive/v3/files"
    archives = []
    with requests.Session() as http:
        http.headers["Authorization"] = "Bearer " + token
        for item in config["archives"]:
            target = f"{base}/{item['file_id']}"
            with http.get(target, params={"alt": "media"}, stream=True, timeout=(9, 15)) as response:
                response.raise_for_status()
                size, digest = 0, sha256()
                for part in response.iter_content(1024**2):
                    size += len(part)
                    if size > item["bytes"] or time.time() >= config["stop_new_work_epoch"]:
                        raise RuntimeError("Original archive length or deadline exceeded")
                    digest.update(part)
            proof = dict(bytes=size, sha256=digest.hexdigest())
            if proof != {key: item[key] for key in proof}:
                raise ValueError("Original archive bytes differ")
            archives.append(dict(role=item["role"], **proof))
        result = dict(status="COLAB_T4_DRIVE_INPUTS_VERIFIED", gpu=gpu, python=platform.python_version(),
                      torch_version=torch.__version__, cuda=torch.version.cuda, scratch_free_bytes=disk,
                      verified_archives=archives, torch_arithmetic=140, elapsed_seconds=time.time()-started,
                      model_queries=0, optimizer_updates=0, physics_controls=0)
        if time.time() >= config["stop_new_work_epoch"]:
            raise TimeoutError("No time to publish within the qualification")
        body = (json.dumps(result, sort_keys=True) + "\n").encode()
        boundary = "doastra_colab_probe_" + config["storage_file_id"]
        meta = json.dumps(dict(id=config["storage_file_id"], name=config["storage_name"],
                               parents=[config["folder_id"]], mimeType="application/json"))
        payload = (f"--{boundary}\r\nContent-Type: application/json\r\n\r\n{meta}\r\n"
                   f"--{boundary}\r\nContent-Type: application/json\r\n\r\n").encode() + body
        payload += f"\r\n--{boundary}--\r\n".encode()
        with http.post("https://www.googleapis.com/upload/drive/v3/files", params={"uploadType": "multipart", "fields": "id"},
                       headers={"Content-Type": f"multipart/related; boundary={boundary}"}, data=payload, timeout=(9, 15)) as response:
            response.raise_for_status()
            if response.json()["id"] != config["storage_file_id"]:
                raise ValueError("Drive committed an unexpected object")
    return dict(file_id=config["storage_file_id"], bytes=len(body), sha256=sha256(body).hexdigest(), result=result)
