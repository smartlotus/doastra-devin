"""Bounded Kaggle native PushT continuation using Drive-backed native inputs.

This script is submitted as a private version of the persistent AB-A Notebook
after the direct Drive probe passes. The large native archive is downloaded
inside Kaggle, verified, and removed only from the Kaggle working directory at
the end of the run. Only JSON receipts are exported back to Drive.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import textwrap
import time

import requests


ENVIRONMENT_MANIFEST_SHA = "008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c"
TEACHER_SHA = "db77f7246d85489a0c47b699c0926f8bc0855b3b60faa68bbf4ff8a884bc6a14"
NATIVE_FILE_ID = "14N-w7UWie126wyzmdkj5conDLilPbhY2"
NATIVE_BYTES = 5335040
NATIVE_SHA = "a0adc50522d82fdcde2a37490ae75cae7dfd06c79657715a9704fb62ca22307a"
FOLDER_ID = "1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def secret() -> dict[str, str]:
    from kaggle_secrets import UserSecretsClient

    value = json.loads(UserSecretsClient().get_secret("DOASTRA_GDRIVE_OAUTH_JSON"))
    return {key: str(value[key]) for key in ("client_id", "client_secret", "refresh_token", "token_uri")}


def drive_token(oauth: dict[str, str]) -> str:
    response = requests.post(
        oauth["token_uri"],
        data={
            "client_id": oauth["client_id"],
            "client_secret": oauth["client_secret"],
            "refresh_token": oauth["refresh_token"],
            "grant_type": "refresh_token",
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def download_native(destination: Path, token: str) -> dict[str, object]:
    response = requests.get(
        f"https://www.googleapis.com/drive/v3/files/{NATIVE_FILE_ID}",
        params={"alt": "media"},
        headers={"Authorization": f"Bearer {token}"},
        stream=True,
        timeout=60,
    )
    response.raise_for_status()
    digest = hashlib.sha256()
    count = 0
    with destination.open("wb") as stream:
        for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
            if chunk:
                stream.write(chunk)
                digest.update(chunk)
                count += len(chunk)
    response.close()
    actual = digest.hexdigest()
    if count != NATIVE_BYTES or actual != NATIVE_SHA:
        destination.unlink(missing_ok=True)
        raise RuntimeError(f"native archive mismatch bytes={count} sha={actual}")
    return {"file_id": NATIVE_FILE_ID, "bytes": count, "sha256": actual}


def extract_safe(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with tarfile.open(archive, "r") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if not target.is_relative_to(root):
                raise RuntimeError("native archive path escapes extraction root")
        tar.extractall(destination)


def child_source() -> str:
    return textwrap.dedent(
        r'''
        import hashlib, json, pathlib, sys
        import numpy as np
        import torch

        native = pathlib.Path("/kaggle/working/ab_a_native/native/inputs")
        source = native / "source"
        scene = next(source.rglob("human_env.xml"))
        info = next(source.rglob("meta/info.json"))
        env_src = next(source.rglob("env_gym_ee.py")).parent
        sys.path.insert(0, str(env_src))
        import os
        os.environ["MUJOCO_GL"] = "egl"
        from env_gym_ee import PushT
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.utils import build_inference_frame, populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES

        models = [p for p in pathlib.Path("/kaggle/input").rglob("model.safetensors") if p.is_file()]
        if len(models) != 1:
            raise RuntimeError(f"teacher model count {len(models)}")
        teacher = models[0].parent
        model_sha = hashlib.sha256((teacher / "model.safetensors").read_bytes()).hexdigest()
        if model_sha != "db77f7246d85489a0c47b699c0926f8bc0855b3b60faa68bbf4ff8a884bc6a14":
            raise RuntimeError("teacher hash mismatch")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        device = torch.device("cuda")
        torch.set_num_threads(1)
        env = PushT(scene)
        observation, _ = env.reset(seed=46005)
        config = PreTrainedConfig.from_pretrained(str(teacher), local_files_only=True)
        config.device = "cuda"
        policy = DiffusionPolicy.from_pretrained(str(teacher), config=config, local_files_only=True)
        policy.eval()
        pre, post = make_pre_post_processors(
            config,
            pretrained_path=str(teacher),
            preprocessor_overrides={"device_processor": {"device": "cuda"}},
        )
        features = json.loads(info.read_text(encoding="utf-8"))["features"]
        frame = build_inference_frame(observation=observation, ds_features=features, device=device)
        processed = pre(frame)
        processed.pop(ACTION, None)
        processed = dict(processed)
        processed[OBS_IMAGES] = torch.stack([processed[key] for key in config.image_features], dim=-4)
        noise = torch.randn(
            (1, int(config.horizon), 2),
            generator=torch.Generator(device=device).manual_seed(9217),
            device=device,
        )
        policy.reset()
        policy._queues = populate_queues(policy._queues, processed)
        batch = {key: torch.stack(list(policy._queues[key]), dim=1) for key in processed if key in policy._queues}
        with torch.inference_mode():
            cond = policy.diffusion._prepare_global_conditioning(batch)
            raw = policy.diffusion.conditional_sample(
                1,
                global_cond=cond,
                generator=torch.Generator(device=device).manual_seed(9218),
                noise=noise,
            )
        physical = post(raw).detach().cpu()
        action = physical[0, 1].numpy().astype(np.float32)
        next_observation, _, terminated, truncated, info_out = env.step(action)
        result = {
            "schema": "ab-a-a02-kaggle-native-continuation-v1",
            "status": "KAGGLE_NATIVE_CONTINUATION_PASS_ENGINEERING_ONLY",
            "teacher_model_sha256": model_sha,
            "native_scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
            "reset_seed": 46005,
            "model_constructions": 1,
            "model_queries": 1,
            "native_controls": 1,
            "optimizer_steps": 0,
            "raw_shape": list(raw.shape),
            "physical_shape": list(physical.shape),
            "served_action": action.tolist(),
            "next_observation_shapes": {
                "cam_top": list(np.asarray(next_observation["cam_top"]).shape),
                "cam_side": list(np.asarray(next_observation["cam_side"]).shape),
            },
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "success": bool(info_out.get("success", False)),
            "dxy": float(info_out["dxy"]),
            "dyaw": float(info_out["dyaw"]),
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
        env.close()
        pathlib.Path("/kaggle/working/AB_A_NATIVE_CONTINUATION_RESULT.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps(result))
        ''',
    )


def upload_receipt(path: Path, token: str) -> dict[str, object]:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    start = requests.post(
        "https://www.googleapis.com/upload/drive/v3/files",
        params={"uploadType": "resumable", "fields": "id,name,size,parents,appProperties"},
        headers={
            "Authorization": f"Bearer {token}",
            "X-Upload-Content-Length": str(len(data)),
            "X-Upload-Content-Type": "application/json",
            "Content-Type": "application/json; charset=UTF-8",
        },
        json={
            "name": f"ab_a_kaggle_{path.name}",
            "parents": [FOLDER_ID],
            "appProperties": {"doastra_line": "ab_a", "sha256": digest},
        },
        timeout=30,
    )
    start.raise_for_status()
    response = requests.put(
        start.headers["Location"],
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Length": str(len(data)),
            "Content-Range": f"bytes 0-{len(data)-1}/{len(data)}",
            "Content-Type": "application/json",
        },
        data=data,
        timeout=30,
    )
    response.raise_for_status()
    return {"file_id": response.json().get("id"), "bytes": len(data), "sha256": digest}


def main() -> int:
    started = time.monotonic()
    status = Path("/kaggle/working/AB_A_NATIVE_KERNEL_STATUS.json")
    status.write_text(json.dumps({"status": "RUNNING", "native_controls": 0}, indent=2), encoding="utf-8")
    try:
        token = drive_token(secret())
        archive = Path("/kaggle/working/ab_a_native.tar")
        download = download_native(archive, token)
        extract_safe(archive, Path("/kaggle/working/ab_a_native"))
        env_manifest = next(
            p for p in Path("/kaggle/input").rglob("manifest.json")
            if p.is_file() and sha(p) == ENVIRONMENT_MANIFEST_SHA
        )
        wheels = env_manifest.parent / "wheels"
        lock = env_manifest.parent / "linux_requirements.lock"
        venv = Path("/kaggle/working/ab_a_native_venv")
        subprocess.run([os.sys.executable, "-m", "venv", "--without-pip", venv], check=True, timeout=120)
        python = venv / "bin/python"
        env = dict(os.environ, PIP_NO_INDEX="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run(
            [os.sys.executable, "-m", "pip", "--python", python, "install", "--no-index", "--require-hashes", "--find-links", wheels, "-r", lock],
            check=True, timeout=1200, env=env,
        )
        child = Path("/kaggle/working/ab_a_native_continuation.py")
        child.write_text(child_source(), encoding="utf-8")
        subprocess.run([python, "-B", child], check=True, timeout=600, env=env)
        result = json.loads(Path("/kaggle/working/AB_A_NATIVE_CONTINUATION_RESULT.json").read_text())
        result["native_archive"] = download
        result["elapsed_seconds"] = time.monotonic() - started
        Path("/kaggle/working/AB_A_NATIVE_CONTINUATION_RESULT.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        exported = upload_receipt(Path("/kaggle/working/AB_A_NATIVE_CONTINUATION_RESULT.json"), token)
        status.write_text(json.dumps({"status": result["status"], "native_controls": 1, "export": exported}, indent=2), encoding="utf-8")
        print(json.dumps(result))
        return 0
    except Exception as error:
        status.write_text(json.dumps({"status": "KAGGLE_NATIVE_CONTINUATION_FAILED", "error_type": type(error).__name__}, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
