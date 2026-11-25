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
import subprocess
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
    p.add_argument("--max_shift_px", type=int, default=72,
                   help="train-sample image translation range, image pixels")
    p.add_argument("--ckpt_every", type=int, default=0,
                   help="save model+optimizer checkpoint every N steps")
    p.add_argument("--upload_parent", default=None,
                   help="Drive parent folder: upload each periodic ckpt")
    p.add_argument("--upload_script", default=None,
                   help="path to drive_upload.py for --upload_parent")
    p.add_argument("--resume_from", default=None,
                   help="periodic-ckpt dir (model/ + opt_sched.pt) to resume")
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
    start_step = 0
    if a.resume_from:
        policy = DiffusionPolicy.from_pretrained(
            Path(a.resume_from) / "model")
    else:
        policy = DiffusionPolicy.from_pretrained(
            patched_policy_dir("lerobot/diffusion_pusht"))
    policy.train().to(a.device)

    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4,
                            betas=(0.95, 0.999), weight_decay=1e-6, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + np.cos(np.pi * s / a.steps)))
    if a.resume_from:
        st = torch.load(Path(a.resume_from) / "opt_sched.pt",
                        map_location=a.device, weights_only=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        start_step = int(st["step"]) + 1
        print(f"resumed from step {start_step}", flush=True)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shift_env = a.max_shift_px * 512.0 / 96.0
    t0 = time.time()
    log = []
    pending_uploads = []
    for step in range(start_step, a.steps):
        batch = sample_batch(data, windows, a.arm, rng, a.device,
                             batch_size=a.batch_size,
                             max_shift_px=a.max_shift_px)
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
        if a.ckpt_every and (step + 1) % a.ckpt_every == 0 and step < a.steps - 1:
            ck = out / f"ckpt_{step + 1:06d}"
            policy.save_pretrained(ck / "model")
            torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(),
                        "step": step}, ck / "opt_sched.pt")
            if a.upload_parent and a.upload_script:
                up = subprocess.Popen(
                    [sys.executable, a.upload_script, "--ckpt", str(ck),
                     "--parent", a.upload_parent,
                     "--name", ck.name], cwd=Path(__file__).parent,
                    env=dict(os.environ))
                pending_uploads.append((up, ck.name))
                print(f"ckpt saved -> {ck.name} (uploading)", flush=True)

    for up, name in pending_uploads:
        if up.wait() != 0:
            print(f"WARN ckpt upload failed: {name}", flush=True)
    policy.save_pretrained(out / "model")
    (out / "train_log.json").write_text(json.dumps(
        {"arm": a.arm, "train_seed": a.train_seed, "steps": a.steps,
         "batch_size": a.batch_size,
         "shift_img_px": a.max_shift_px,
         "shift_env_px": round(shift_env, 2),
         "resumed_from_step": start_step,
         "log": log}, indent=1))
    print("SAVED", out / "model", flush=True)


if __name__ == "__main__":
    main()
