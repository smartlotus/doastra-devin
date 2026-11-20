"""Run two bounded G05 Diffusion queries on one rendered PushT reset."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import traceback


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "reports/ab_a/A02"
TEACHER = Path("D:/doastraforgpt_scratch/ab_a_g05_teacher_db77f724")
RESET_SEED = 46005
MODEL_SHA = "db77f7246d85489a0c47b699c0926f8bc0855b3b60faa68bbf4ff8a884bc6a14"


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run(record: dict, requested_device: str) -> None:
    sys.path.insert(0, str(ROOT))
    from research.ab_a.runtime_probe import prepare_local_imports, verify_file

    source = read_json(OUTPUT / "LOCAL_PUSHT_INPUTS.json")
    for row in source["files"]:
        verify_file(ROOT / row["local_path"], row["sha256"])
    scene_row = next(row for row in source["files"] if row["path"].endswith("/human_env.xml"))
    info_row = next(row for row in source["files"] if row["path"].endswith("/meta/info.json"))
    scene = ROOT / scene_row["local_path"]
    info = ROOT / info_row["local_path"]
    record["source_files_verified"] = len(source["files"])
    record["scene_sha256"] = scene_row["sha256"]
    record["model_sha256"] = sha256_file(TEACHER / "model.safetensors")
    if record["model_sha256"] != MODEL_SHA:
        raise ValueError("G05 model hash changed")

    prepare_local_imports()
    sys.path.insert(0, str(ROOT / "src"))

    import numpy as np
    import torch
    import mujoco
    from env_gym_ee import PushT
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.utils import build_inference_frame, populate_queues
    from lerobot.utils.constants import ACTION, OBS_IMAGES

    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA is unavailable in this Python runtime")
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    env = PushT(scene)
    try:
        observation, _ = env.reset(seed=RESET_SEED)
        record["resets"] = 1
        record["rendered_shapes"] = {
            name: list(np.asarray(observation[name]).shape)
            for name in ("cam_top", "cam_side")
        }
        config = PreTrainedConfig.from_pretrained(str(TEACHER), local_files_only=True)
        config.device = requested_device
        policy = DiffusionPolicy.from_pretrained(
            str(TEACHER), config=config, local_files_only=True,
        )
        record["model_constructions"] = 1
        policy.eval()
        pre, post = make_pre_post_processors(
            config,
            pretrained_path=str(TEACHER),
            preprocessor_overrides={"device_processor": {"device": requested_device}},
        )
        features = read_json(info)["features"]
        raw_observation = {
            **observation,
            "cam_top": np.asarray(observation["cam_top"]).copy(),
            "cam_side": np.asarray(observation["cam_side"]).copy(),
        }
        frame = build_inference_frame(
            observation=raw_observation,
            ds_features=features,
            device=device,
        )
        processed = pre(frame)
        processed.pop(ACTION, None)
        processed = dict(processed)
        processed[OBS_IMAGES] = torch.stack(
            [processed[key] for key in config.image_features], dim=-4,
        )
        generator = torch.Generator(device=device).manual_seed(9217)
        noise = torch.randn(
            (1, int(config.horizon), 2), generator=generator, device=device,
        )

        def query():
            policy.reset()
            policy._queues = populate_queues(policy._queues, processed)
            model_batch = {
                key: torch.stack(list(policy._queues[key]), dim=1)
                for key in processed
                if key in policy._queues
            }
            with torch.inference_mode():
                global_cond = policy.diffusion._prepare_global_conditioning(model_batch)
                output = policy.diffusion.conditional_sample(
                    1,
                    global_cond=global_cond,
                    generator=torch.Generator(device=device).manual_seed(9218),
                    noise=noise.clone(),
                )
            physical = post(output)
            return output.detach().cpu(), physical.detach().cpu()

        raw_a, physical_a = query()
        raw_b, physical_b = query()
        record["model_queries"] = 2
        if tuple(raw_a.shape) != (1, 16, 2):
            raise ValueError(f"unexpected raw action shape {tuple(raw_a.shape)}")
        if tuple(physical_a.shape) != (1, 16, 2):
            raise ValueError(f"unexpected physical action shape {tuple(physical_a.shape)}")
        if not torch.isfinite(raw_a).all() or not torch.isfinite(physical_a).all():
            raise ValueError("policy output contains nonfinite values")
        raw_delta = float((raw_a - raw_b).abs().max())
        physical_delta = float((physical_a - physical_b).abs().max())
        if raw_delta != 0.0 or physical_delta != 0.0:
            raise ValueError(
                f"fixed-noise repeated query changed: raw={raw_delta}, physical={physical_delta}"
            )
        record.update(
            raw_shape=list(raw_a.shape),
            physical_shape=list(physical_a.shape),
            served_slice=[1, 7],
            raw_sha256=hashlib.sha256(raw_a.numpy().tobytes()).hexdigest(),
            physical_sha256=hashlib.sha256(physical_a.numpy().tobytes()).hexdigest(),
            repeated_raw_max_abs_delta=raw_delta,
            repeated_physical_max_abs_delta=physical_delta,
            served_action_first=physical_a[0, 1].tolist(),
            peak_cuda_allocated_bytes=(
                int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None
            ),
            peak_cuda_reserved_bytes=(
                int(torch.cuda.max_memory_reserved()) if device.type == "cuda" else None
            ),
        )
        del policy
        if device.type == "cuda":
            torch.cuda.empty_cache()
    finally:
        env.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(OUTPUT) or output.exists():
        parser.error("Output must be a new file under reports/ab_a/A02")
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        parser.error("Use python -I -B")
    record = {
        "schema": "ab-a-a02-teacher-query-probe-v1",
        "observed_at": datetime.now().astimezone().isoformat(),
        "scope": "ENGINEERING_ONLY_RENDERED_RESET_TWO_FIXED_NOISE_QUERIES",
        "teacher_root": str(TEACHER),
        "reset_seed": RESET_SEED,
        "model_constructions": 0,
        "model_queries": 0,
        "native_controls": 0,
        "resets": 0,
        "network": "offline audit hook",
    }
    try:
        run(record, args.device)
        record["status"] = "TEACHER_QUERY_PARITY_PASS_FIXED_NOISE"
    except Exception as error:
        record.update(
            status="TEACHER_QUERY_PROBE_FAILED",
            error=str(error),
            traceback=traceback.format_exc(),
        )
    with output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(record["status"])
    return 0 if record["status"] == "TEACHER_QUERY_PARITY_PASS_FIXED_NOISE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
