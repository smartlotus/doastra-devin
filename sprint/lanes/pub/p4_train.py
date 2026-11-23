#!/usr/bin/env python3
"""P4 fine-tune: diffusion_pusht -> {CTRL,INV,EQ} x seed.

Same optimizer/schedule for every arm; the only difference is the training-data
transform (arm). Steps are fixed after the CTRL single-seed pilot.

    LEROBOT_SRC=/content/lerobot-old python3 p4_train.py \
        --arm CTRL --train_seed 0 --steps 4000 --out_dir ckpt/CTRL_0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
LEROBOT_SRC = os.environ.get("LEROBOT_SRC", "/content/lerobot-old")
sys.path.insert(0, LEROBOT_SRC)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from p4_data import build_windows, load_pusht, sample_batch  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["CTRL", "INV", "EQ"])
    p.add_argument("--train_seed", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--log_every", type=int, default=100)
    a = p.parse_args()

    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy

    from run_p1 import patched_policy_dir  # strips device/use_amp from config

    rng = np.random.default_rng(a.train_seed)
    torch.manual_seed(a.train_seed)

    data = load_pusht()
    windows = build_windows(data)
    policy = DiffusionPolicy.from_pretrained(
        patched_policy_dir("lerobot/diffusion_pusht"))
    policy.train().to(a.device)

    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4,
                            betas=(0.95, 0.999), weight_decay=1e-6, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + np.cos(np.pi * s / a.steps)))

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = []
    for step in range(a.steps):
        batch = sample_batch(data, windows, a.arm, rng, a.device,
                             batch_size=a.batch_size)
        res = policy.forward(batch)
        res["loss"].backward()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % a.log_every == 0 or step == a.steps - 1:
            rec = {"step": step, "loss": float(res["loss"].item()),
                   "elapsed_s": round(time.time() - t0, 1)}
            log.append(rec)
            print(rec, flush=True)

    policy.save_pretrained(out / "model")
    (out / "train_log.json").write_text(json.dumps(
        {"arm": a.arm, "train_seed": a.train_seed, "steps": a.steps,
         "batch_size": a.batch_size, "log": log}, indent=1))
    print("SAVED", out / "model", flush=True)


if __name__ == "__main__":
    main()
