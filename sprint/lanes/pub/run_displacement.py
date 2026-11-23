#!/usr/bin/env python3
"""P2+: non-terminating displaced rollout for gym_pusht.

One CLI invocation evaluates ONE condition (kind + delta) over a seed list:
builds an AsyncVectorEnv of DisplacedPushTEnv copies (never terminates on
success), runs the full horizon, records per-step block_pose / pos_agent,
then computes coverage post-hoc against BOTH the episode goal pose and the
home goal pose via the env's own shapely geometry (displacement.coverage).

Output: PROTOCOL JSONL rows (one per episode) + an .npz with the full
per-step trajectories (kept on Drive at scale, small runs may commit it).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

LEROBOT_SRC = os.environ.get("LEROBOT_SRC", "/content/lerobot-old")
if os.path.isdir(LEROBOT_SRC) and LEROBOT_SRC not in sys.path:
    sys.path.insert(0, LEROBOT_SRC)

from huggingface_hub import snapshot_download  # noqa: E402

from displacement import (  # noqa: E402
    CoverageOracle, DisplacedPushTEnv, SUCCESS_THRESHOLD,
    displaced_state_feasible, screen_seeds,
)
from run_p1 import patched_policy_dir  # noqa: E402

HOME_GOAL = np.array([256.0, 256.0, np.pi / 4])


def _probe_state(probe, seed):
    """Reset the probe to `seed` (same kind/delta as the workers, so it lands
    in the identical displaced start state) and return it for checks."""
    probe.reset(seed=seed)
    return probe


def run(policy_id, seeds, kind, delta, batch_size, device, out_jsonl,
        out_traj, platform, git_sha, run_id, arm, train_seed,
        horizon=300, policy=None):
    import gymnasium as gym
    from lerobot.common.envs.configs import PushtEnv
    from lerobot.common.envs.utils import preprocess_observation
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.common.policies.vqbet.modeling_vqbet import VQBeTPolicy

    env_cfg = PushtEnv()
    kw = {k: v for k, v in env_cfg.gym_kwargs.items()
          if k != "max_episode_steps"}
    env = gym.vector.AsyncVectorEnv(
        [lambda: DisplacedPushTEnv(kind=kind, delta=delta, **kw)
         for _ in range(batch_size)])
    probe = DisplacedPushTEnv(kind=kind, delta=delta, **kw)
    if policy is None:
        policy_cls = VQBeTPolicy if "vqbet" in policy_id else DiffusionPolicy
        policy = policy_cls.from_pretrained(patched_policy_dir(policy_id))
        policy.eval().to(device)
        torch.manual_seed(int(seeds[0]))
        np.random.seed(int(seeds[0]))

    records, trajs = [], []
    oracle = None  # built lazily: block bodies exist only after a reset
    t_run = time.time()
    n_batches = -(-len(seeds) // batch_size)
    for batch_ix in range(n_batches):
        batch = seeds[batch_ix * batch_size:(batch_ix + 1) * batch_size]
        policy.reset()
        observation, reset_info = env.reset(
            seed=batch + [None] * (env.num_envs - len(batch)))
        block0 = np.array([tuple(p) for p in reset_info["block_pose"]])
        goal_pose = np.array([tuple(p) for p in reset_info["goal_pose"]])
        feasible = [displaced_state_feasible(
            _probe_state(probe, int(batch[i])), HOME_GOAL)
            for i in range(len(batch))]
        if oracle is None:
            oracle = CoverageOracle(probe)
        bp_seq = [[] for _ in range(env.num_envs)]
        ap_seq = [[] for _ in range(env.num_envs)]
        t_b0 = time.time()
        t_policy = t_envstep = 0.0
        for step in range(horizon):
            obs = preprocess_observation(observation)
            obs = {k: obs[k].to(device, non_blocking=True) for k in obs}
            t_p = time.time()
            with torch.inference_mode():
                action = policy.select_action(obs)
            t_policy += time.time() - t_p
            t_e = time.time()
            observation, _, _, _, info = env.step(action.to("cpu").numpy())
            t_envstep += time.time() - t_e
            for i in range(len(batch)):
                bp_seq[i].append([float(x) for x in info["block_pose"][i]])
                ap_seq[i].append([float(x) for x in info["pos_agent"][i]])
        for i in range(len(batch)):
            block_reset = np.asarray(block0[i])
            goal_cur = np.asarray(goal_pose[i])
            bp = np.array(bp_seq[i])
            cov_cur = [float(oracle.coverage(p, goal_cur)) for p in
                       [block_reset] + list(bp)]
            cov_home = [float(oracle.coverage(p, HOME_GOAL)) for p in
                        [block_reset] + list(bp)]
            hit_cur = [s for s, c in enumerate(cov_cur) if c > SUCCESS_THRESHOLD]
            hit_home = [s for s, c in enumerate(cov_home) if c > SUCCESS_THRESHOLD]
            def hold(covs):
                r = 0
                for c in covs:
                    r = r + 1 if c > SUCCESS_THRESHOLD else 0
                    if r >= 10:
                        return True
                return False
            end = bp[-1]
            rec = {
                "platform": platform,
                "run_id": run_id,
                "git_sha": git_sha,
                "policy_id": policy_id.split("/")[-1],
                "arm": arm,
                "train_seed": train_seed,
                "kind": kind or "home",
                "g": [float(delta[0]), float(delta[1])]
                     if kind in ("goal", "joint") else [0.0, 0.0],
                "object_shift": [float(delta[0]), float(delta[1])]
                     if kind in ("object", "joint") else [0.0, 0.0],
                "reset_seed": int(batch[i]),
                "valid": bool(feasible[i]),
                "horizon": int(horizon),
                "hit_current_first": bool(hit_cur),
                "hit_current_hold10": hold(cov_cur),
                "hit_current_final": bool(cov_cur[-1] > SUCCESS_THRESHOLD),
                "hit_home_first": bool(hit_home),
                "hit_home_hold10": hold(cov_home),
                "hit_home_final": bool(cov_home[-1] > SUCCESS_THRESHOLD),
                "t_first_current": int(hit_cur[0]) if hit_cur else None,
                "t_first_home": int(hit_home[0]) if hit_home else None,
                "endpoint": [float(end[0] - HOME_GOAL[0]),
                             float(end[1] - HOME_GOAL[1])],
                "block_pose_reset": [float(x) for x in block_reset],
                "block_pose_end": [float(x) for x in end],
                "goal_pose": [float(x) for x in goal_cur],
                "final_coverage_current": cov_cur[-1],
                "final_coverage_home": cov_home[-1],
                "max_coverage_current": float(max(cov_cur)),
                "steps_in_tolerance_current": int(
                    sum(1 for c in cov_cur if c > SUCCESS_THRESHOLD)),
                "wall_s": None,
            }
            records.append(rec)
            trajs.append({"reset_seed": int(batch[i]),
                          "block_pose": bp.tolist(),
                          "agent_pos": [[float(a) for a in p] for p in ap_seq[i]],
                          "cov_current": cov_cur, "cov_home": cov_home})
        print(f"batch {batch_ix + 1}/{n_batches} "
              f"{time.time() - t_b0:.0f}s "
              f"(policy {t_policy:.0f}s env {t_envstep:.0f}s)", flush=True)

    total_wall = time.time() - t_run
    for r in records:
        r["wall_s"] = round(total_wall / len(records), 3)
    if out_jsonl:
        Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
        with open(out_jsonl, "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
    if out_traj:
        Path(out_traj).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_traj, trajectories=json.dumps(trajs))
    env.close()
    probe.close()
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="lerobot/diffusion_pusht")
    p.add_argument("--seeds_file", default="eval_seeds.json")
    p.add_argument("--kind", default="home",
                   choices=["home", "object", "goal", "joint"])
    p.add_argument("--delta", nargs=2, type=float, default=[0.0, 0.0])
    p.add_argument("--arm", default="PUBLIC")
    p.add_argument("--train_seed", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--platform", default="gym_pusht")
    p.add_argument("--git_sha", default="unknown")
    p.add_argument("--run_id", default="p3")
    p.add_argument("--horizon", type=int, default=300)
    p.add_argument("--out_jsonl", default="rows.jsonl")
    p.add_argument("--out_traj", default=None)
    p.add_argument("--screen_seeds", type=int, default=0,
                   help="if >0, only screen N feasible seeds and print them")
    a = p.parse_args()
    if a.screen_seeds:
        env = DisplacedPushTEnv(kind="home", obs_type="state")
        seeds, rejected = screen_seeds(env, n_needed=a.screen_seeds)
        print(json.dumps({"seeds": seeds, "rejected": rejected}))
        sys.exit(0)
    seeds = json.loads(Path(a.seeds_file).read_text())
    run(a.policy, seeds, None if a.kind == "home" else a.kind,
        np.asarray(a.delta), a.batch_size, a.device, a.out_jsonl,
        a.out_traj, a.platform, a.git_sha, a.run_id, a.arm, a.train_seed,
        horizon=a.horizon)
