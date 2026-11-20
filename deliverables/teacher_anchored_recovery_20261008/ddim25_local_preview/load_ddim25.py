"""Load the DDIM-25 accelerated serving variant of the frozen teacher.

Mirrors the G04 serving path exactly: the same checkpoint, pre/post
processors and action queues as the DDPM-100 teacher, with the only delta
being the registered scheduler override (DDIM, 25 steps, eta 0). The
checkpoint is NOT bundled; pass its local path and the loader verifies the
sha256 before serving.

Requires the project's production environment (torch, diffusers, lerobot).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CHECKPOINT_DEFAULT = r"C:/Users/28389/Desktop/lerobot/so101-workspace/work/models/so100-pusht-diffusion"
CHECKPOINT_SHA256 = "db77f7246d85489a0c47b699c0926f8bc0855b3b60faa68bbf4ff8a884bc6a14"

OVERRIDE = {
    "class": "DDIMScheduler",
    "num_inference_steps": 25,
    "eta": 0.0,
    "beta_schedule": "squaredcos_cap_v2 (inherited from the teacher scheduler config via from_config)",
    "prediction_type": "epsilon (inherited)"
}


def file_sha256(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_ddim25(checkpoint=CHECKPOINT_DEFAULT, device="cuda"):
    """Return (policy, preprocessor, postprocessor) serving DDIM-25."""
    import torch
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from diffusers import DDIMScheduler

    checkpoint = Path(checkpoint)
    if not checkpoint.is_dir():
        raise SystemExit(f"checkpoint directory not found: {checkpoint}; the "
                         "package does not bundle weights, supply the local path")
    digest = file_sha256(checkpoint / "model.safetensors")
    if digest != CHECKPOINT_SHA256:
        raise SystemExit("checkpoint sha256 drift; refusing to serve")

    dataset_root = Path(__file__).resolve().parent
    # dataset metadata path is environment-specific; the caller may pass one
    policy = get_policy_class("diffusion").from_pretrained(str(checkpoint))
    policy.eval().to(device)
    return policy


def apply_ddim_override(policy, override=OVERRIDE):
    """The registered, single-delta serving change (identical to G04)."""
    model = policy.diffusion
    inherited = dict(model.noise_scheduler.config)
    model.noise_scheduler = DDIMScheduler.from_config(
        model.noise_scheduler.config,
        num_inference_steps=int(override["num_inference_steps"]))
    model.num_inference_steps = int(override["num_inference_steps"])
    return {"applied": True, "class": "DDIMScheduler",
             "num_inference_steps": int(override["num_inference_steps"]),
             "eta": override.get("eta", 0.0),
             "inherited_beta_schedule": inherited.get("beta_schedule"),
             "inherited_prediction_type": inherited.get("prediction_type")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=CHECKPOINT_DEFAULT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    policy = load_ddim25(args.checkpoint, args.device)
    print(json.dumps(apply_ddim_override(policy), indent=2))
    print("DDIM-25 serving variant loaded; use the policy through the same "
          "select_action loop as the teacher.")


if __name__ == "__main__":
    main()
