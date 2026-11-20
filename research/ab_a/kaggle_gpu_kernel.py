"""Kaggle GPU qualification for the recovered AB-A G05 teacher.

The submitted script restores the already-qualified Linux wheelhouse into an
isolated interpreter, loads the pinned teacher input, and performs two fixed
random-stream 16-step queries on synthetic two-camera observations. It does
not control a simulator, train an optimizer, or use Internet access.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import textwrap
import time


ENVIRONMENT_MANIFEST_SHA = "008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c"
TEACHER_SHA = "db77f7246d85489a0c47b699c0926f8bc0855b3b60faa68bbf4ff8a884bc6a14"
LEROBOT_DIFFUSION_SHA = "3692491e0306bb505465c4ac76de3cce6e4a0ff5cd900b26b4c4c1e3ab7261a4"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def find_input(name: str) -> Path:
    matches = [path for path in Path("/kaggle/input").rglob(name) if path.is_file()]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {name}, found {len(matches)}")
    return matches[0]


def child_source() -> str:
    return textwrap.dedent(
        r'''
        import hashlib, json, pathlib, sys
        import numpy as np
        import torch

        root = pathlib.Path("/kaggle/input")
        models = [p for p in root.rglob("model.safetensors") if p.is_file()]
        if len(models) != 1:
            raise RuntimeError(f"teacher model count {len(models)}")
        teacher = models[0].parent
        info = next(p for p in root.rglob("info.json") if p.is_file())
        model_sha = hashlib.sha256((teacher / "model.safetensors").read_bytes()).hexdigest()
        if model_sha != "db77f7246d85489a0c47b699c0926f8bc0855b3b60faa68bbf4ff8a884bc6a14":
            raise RuntimeError("teacher model hash differs")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the Kaggle child runtime")
        device = torch.device("cuda")
        torch.set_num_threads(1)
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.utils import build_inference_frame, populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES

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
        rng = np.random.default_rng(46005)
        observation = {
            "cam_top": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "cam_side": rng.integers(0, 256, (224, 224, 3), dtype=np.uint8),
            "Rotation": 0.11, "Pitch": -0.23, "Elbow": 0.34,
            "Wrist_Pitch": 0.05, "Wrist_Roll": -0.07,
        }
        frame = build_inference_frame(observation=observation, ds_features=features, device=device)
        processed = pre(frame)
        processed.pop(ACTION, None)
        processed = dict(processed)
        processed[OBS_IMAGES] = torch.stack(
            [processed[key] for key in config.image_features], dim=-4
        )
        noise = torch.randn(
            (1, int(config.horizon), 2),
            generator=torch.Generator(device=device).manual_seed(9217),
            device=device,
        )

        def query():
            policy.reset()
            policy._queues = populate_queues(policy._queues, processed)
            batch = {
                key: torch.stack(list(policy._queues[key]), dim=1)
                for key in processed if key in policy._queues
            }
            with torch.inference_mode():
                cond = policy.diffusion._prepare_global_conditioning(batch)
                raw = policy.diffusion.conditional_sample(
                    1, global_cond=cond,
                    generator=torch.Generator(device=device).manual_seed(9218),
                    noise=noise.clone(),
                )
            physical = post(raw)
            return raw.detach().cpu(), physical.detach().cpu()

        raw_a, physical_a = query()
        raw_b, physical_b = query()
        raw_delta = float((raw_a - raw_b).abs().max())
        physical_delta = float((physical_a - physical_b).abs().max())
        if tuple(raw_a.shape) != (1, 16, 2) or tuple(physical_a.shape) != (1, 16, 2):
            raise RuntimeError(f"unexpected shapes {tuple(raw_a.shape)} {tuple(physical_a.shape)}")
        if not torch.isfinite(raw_a).all() or not torch.isfinite(physical_a).all():
            raise RuntimeError("nonfinite teacher output")
        if raw_delta != 0.0 or physical_delta != 0.0:
            raise RuntimeError(f"fixed random stream changed {raw_delta} {physical_delta}")
        result = {
            "schema": "ab-a-a02-kaggle-gpu-query-v1",
            "status": "KAGGLE_GPU_TEACHER_QUERY_PASS",
            "python": sys.version,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0),
            "teacher_model_sha256": model_sha,
            "model_constructions": 1,
            "model_queries": 2,
            "optimizer_steps": 0,
            "native_controls": 0,
            "raw_shape": list(raw_a.shape),
            "physical_shape": list(physical_a.shape),
            "served_slice": [1, 7],
            "raw_sha256": hashlib.sha256(raw_a.numpy().tobytes()).hexdigest(),
            "physical_sha256": hashlib.sha256(physical_a.numpy().tobytes()).hexdigest(),
            "repeated_raw_max_abs_delta": raw_delta,
            "repeated_physical_max_abs_delta": physical_delta,
            "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
        pathlib.Path("/kaggle/working/AB_A_GPU_QUERY_RESULT.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        print(json.dumps(result))
        ''',
    )


def main() -> int:
    out = Path("/kaggle/working/AB_A_GPU_KERNEL_STATUS.json")
    started = time.monotonic()
    record = {
        "schema": "ab-a-a02-kaggle-gpu-kernel-status-v1",
        "status": "RUNNING",
        "environment_manifest_sha256": ENVIRONMENT_MANIFEST_SHA,
        "teacher_model_sha256": TEACHER_SHA,
        "scientific_queries": 0,
        "optimizer_steps": 0,
        "native_controls": 0,
    }
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    try:
        env_manifest = next(
            path for path in Path("/kaggle/input").rglob("manifest.json")
            if path.is_file() and sha(path) == ENVIRONMENT_MANIFEST_SHA
        )
        teacher_manifest = find_input("AB_A_INPUT_MANIFEST.json")
        metadata = json.loads(teacher_manifest.read_text(encoding="utf-8-sig"))
        if metadata.get("teacher_model_sha256") != TEACHER_SHA:
            raise RuntimeError("teacher input manifest differs")
        wheels = env_manifest.parent / "wheels"
        lock = env_manifest.parent / "linux_requirements.lock"
        destination = Path("/kaggle/working/ab_a_venv")
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", destination],
            check=True, timeout=120,
        )
        python = destination / "bin/python"
        child_env = dict(
            os.environ,
            PIP_NO_INDEX="1",
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "--python", python, "install", "--no-index",
             "--require-hashes", "--find-links", wheels, "-r", lock],
            check=True, timeout=1200, env=child_env,
        )
        child = Path("/kaggle/working/ab_a_query.py")
        child.write_text(child_source(), encoding="utf-8")
        subprocess.run([python, "-B", child], check=True, timeout=360, env=child_env)
        result = json.loads(Path("/kaggle/working/AB_A_GPU_QUERY_RESULT.json").read_text())
        record.update(result=result, status=result["status"], elapsed_seconds=time.monotonic() - started)
    except Exception as exc:
        record.update(
            status="KAGGLE_GPU_TEACHER_QUERY_FAILED",
            error_type=type(exc).__name__,
            elapsed_seconds=time.monotonic() - started,
        )
        out.write_text(json.dumps(record, indent=2), encoding="utf-8")
        raise
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
