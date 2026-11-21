#!/usr/bin/env python3
"""P1 baseline reproduction for gym-pusht + lerobot/diffusion_pusht.

Replicates lerobot@3c0a209f9fac4d2a57617e686a7f2a2309144ba2
`lerobot/scripts/eval.py::rollout` step-for-step (same seeding scheme,
same preprocess_observation -> select_action -> env.step pipeline), and
additionally captures per-step `coverage`/`block_pose` from env info so the
per-episode records match the sprint protocol JSONL schema.

Reset-time coverage cannot be read through the vector env (private attrs are
blocked), so an auxiliary single env re-runs each reset with the same seed —
VectorEnv seeds sub-envs identically — and calls _get_coverage() directly.

Works on local CPU (venv ~/.venvs-pub-old) and Colab (lerobot source on
sys.path). The policy's config.json on the Hub carries `device`/`use_amp`
keys that this lerobot commit's DiffusionConfig rejects; we snapshot the
model locally and strip those two keys before loading.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

LEROBOT_SRC = os.environ.get("LEROBOT_SRC", "/content/lerobot-old")
if os.path.isdir(LEROBOT_SRC) and LEROBOT_SRC not in sys.path:
    sys.path.insert(0, LEROBOT_SRC)

from huggingface_hub import snapshot_download  # noqa: E402

SUCCESS_THRESHOLD = 0.95


def patched_policy_dir(repo_id: str, cfg_patch: dict | None = None) -> str:
    # a local checkpoint directory (e.g. a P4 fine-tune output) is used as-is;
    # anything else is treated as a HF hub id and snapshot-downloaded
    src = Path(repo_id) if Path(repo_id).is_dir() else Path(snapshot_download(repo_id))
    dst = Path(tempfile.mkdtemp(prefix="pusht_policy_")) / "model"
    # dereference: HF snapshot files are relative symlinks into blobs/, which
    # would break after copying into /tmp
    shutil.copytree(src, dst, symlinks=False)
    cfg_path = dst / "config.json"
    cfg = json.loads(cfg_path.read_text())
    for k in ("device", "use_amp"):
        cfg.pop(k, None)
    if cfg_patch:  # e.g. {"num_inference_steps": 10, "noise_scheduler_type": "DDIM"}
        cfg.update(cfg_patch)
    cfg_path.write_text(json.dumps(cfg, indent=2))
    return str(dst)


def make_probe_env(env_cfg):
    import gymnasium as gym
    import gym_pusht  # noqa: F401

    return gym.make(f"gym_pusht/{env_cfg.task}", **env_cfg.gym_kwargs)


def run(policy_id: str, n_episodes: int, batch_size: int, seed_start: int,
        device: str, out_jsonl: str, out_summary: str, platform: str,
        git_sha: str, run_id: str) -> None:
    from lerobot.common.envs.configs import PushtEnv
    from lerobot.common.envs.factory import make_env
    from lerobot.common.envs.utils import preprocess_observation
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.common.policies.vqbet.modeling_vqbet import VQBeTPolicy

    policy_cls = VQBeTPolicy if "vqbet" in policy_id else DiffusionPolicy
    t0 = time.time()
    env_cfg = PushtEnv()
    env = make_env(env_cfg, n_envs=batch_size, use_async_envs=True)
    probe = make_probe_env(env_cfg)
    policy = policy_cls.from_pretrained(patched_policy_dir(policy_id))
    policy.eval().to(device)
    # deterministic action sampling: policies draw torch/numpy noise per step
    torch.manual_seed(seed_start)
    np.random.seed(seed_start)
    n_batches = -(-n_episodes // batch_size)
    records = []
    t_run = time.time()

    for batch_ix in range(n_batches):
        seeds = [seed_start + batch_ix * batch_size + i for i in range(batch_size)]
        # --- begin replicated rollout() loop (lerobot@3c0a209) ---
        policy.reset()
        observation, reset_info = env.reset(seed=seeds)
        done = np.array([False] * env.num_envs)
        max_steps = env_cfg.episode_length
        cov_seq = {i: [] for i in range(env.num_envs)}
        pose_seq = {i: [] for i in range(env.num_envs)}
        block_reset = np.array([tuple(r) for r in reset_info["block_pose"]])
        goal_pose = np.array([tuple(r) for r in reset_info["goal_pose"]])
        done_step = np.full(env.num_envs, -1)
        success = np.zeros(env.num_envs, dtype=bool)
        t_b0 = time.time()

        step = 0
        while not np.all(done):
            obs = preprocess_observation(observation)
            obs = {k: obs[k].to(device, non_blocking=True) for k in obs}
            with torch.inference_mode():
                action = policy.select_action(obs)
            action = action.to("cpu").numpy()
            observation, reward, terminated, truncated, info = env.step(action)
            finals = info.get("final_info") if "final_info" in info else [None] * env.num_envs
            for i in np.where(~done)[0]:
                if (terminated[i] or truncated[i]) and finals is not None and finals[i] is not None:
                    cov_seq[i].append(float(finals[i]["coverage"]))
                    pose_seq[i].append([float(x) for x in finals[i]["block_pose"]])
                else:
                    cov_seq[i].append(float(info["coverage"][i]))
                    pose_seq[i].append([float(x) for x in info["block_pose"][i]])
            for i in np.where((terminated | truncated) & ~done)[0]:
                done_step[i] = step
                fi = finals[i] if finals is not None else None
                success[i] = bool(fi and fi.get("is_success"))
            done = terminated | truncated | done
            step += 1
        # --- end replicated loop ---

        for i in range(env.num_envs):
            # reset-time coverage via identical-seed probe env
            probe.reset(seed=seeds[i])
            cov0 = float(probe.unwrapped._get_coverage())
            cov = [cov0] + cov_seq[i]
            hit_steps = [s for s, c in enumerate(cov) if c > SUCCESS_THRESHOLD]
            t_first = hit_steps[0] if hit_steps else None
            hold10 = False
            run_n = 0
            for c in cov:
                run_n = run_n + 1 if c > SUCCESS_THRESHOLD else 0
                if run_n >= 10:
                    hold10 = True
                    break
            end = pose_seq[i][-1]
            hit = t_first is not None
            records.append({
                "platform": platform,
                "run_id": run_id,
                "git_sha": git_sha,
                "policy_id": policy_id,
                "arm": "baseline",
                "train_seed": None,
                "kind": "home",
                "g": [0.0, 0.0],
                "object_shift": [0.0, 0.0],
                "reset_seed": int(seeds[i]),
                "valid": bool(cov0 <= SUCCESS_THRESHOLD),
                "horizon": int(done_step[i] + 1 if done_step[i] >= 0 else step),
                "hit_current_first": hit,
                "hit_current_hold10": hold10,
                "hit_current_final": bool(cov[-1] > SUCCESS_THRESHOLD),
                "hit_home_first": hit,
                "hit_home_hold10": hold10,
                "hit_home_final": bool(cov[-1] > SUCCESS_THRESHOLD),
                "t_first_current": t_first,
                "t_first_home": t_first,
                "endpoint": [float(end[0] - goal_pose[i][0]), float(end[1] - goal_pose[i][1])],
                "block_pose_reset": [float(x) for x in block_reset[i]],
                "block_pose_end": [float(x) for x in end],
                "final_coverage": cov[-1],
                "wall_s": None,
            })
        print(f"batch {batch_ix + 1}/{n_batches} done in {time.time() - t_b0:.0f}s", flush=True)

    total_wall = time.time() - t_run
    for r in records:
        r["wall_s"] = round(total_wall / len(records), 3)
    with open(out_jsonl, "w") as f:
        for r in records[:n_episodes]:
            f.write(json.dumps(r) + "\n")
    valid = [r for r in records[:n_episodes] if r["valid"]]
    k = sum(r["hit_current_first"] for r in valid)
    summary = {
        "policy_id": policy_id,
        "platform": platform,
        "device": device,
        "n_episodes": n_episodes,
        "n_valid": len(valid),
        "n_invalid": n_episodes - len(valid),
        "seed_start": seed_start,
        "success": k,
        "success_rate": k / len(valid) if valid else None,
        "wall_s_total": round(total_wall, 1),
        "setup_s": round(t_run - t0, 1),
        "success_threshold": SUCCESS_THRESHOLD,
        "max_episode_steps": int(max_steps),
    }
    Path(out_summary).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="lerobot/diffusion_pusht")
    p.add_argument("--n_episodes", type=int, default=200)
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--seed_start", type=int, default=2000)
    p.add_argument("--device", default="cuda")
    p.add_argument("--platform", default="local")
    p.add_argument("--git_sha", default="unknown")
    p.add_argument("--run_id", default="p1")
    p.add_argument("--out_jsonl", default="p1_episodes.jsonl")
    p.add_argument("--out_summary", default="p1_summary.json")
    a = p.parse_args()
    run(a.policy, a.n_episodes, a.batch_size, a.seed_start, a.device,
        a.out_jsonl, a.out_summary, a.platform, a.git_sha, a.run_id)
