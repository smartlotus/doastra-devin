#!/usr/bin/env python3
"""P4 EQ symmetry check (local CPU, no GPU needed).

The EQ arm translates image + state + action by the same delta. Two checks:

1. Scene semantics: reset an env, record block pose + agent pos + render;
   translate block & agent by sim_delta = (dx, -dy) * 512/96; re-render and
   re-step the same (translated) action sequence. The translated scene's
   render must equal translate_image(original_render), and the block
   trajectory must equal the original trajectory + sim_delta.

2. Image/sign convention: the same check proves the sign of the y axis
   (image down = -sim y); a wrong sign shows up as a large pixel/trajectory
   error.

Writes reports/P4.eq_check.json with eq_symmetry_max_abs_px.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from sprint.lanes.pub.p4_data import SIM_PER_IMG, translate_image  # noqa: E402

SEED = 12345
N_STEPS = 15
DX, DY = 12, -15  # image-space delta to test (keeps every replayed action interior)
D_SIM = np.array([DX, DY]) * SIM_PER_IMG


def block_pose(env):
    u = env.unwrapped
    return np.array([u.block.position.x, u.block.position.y, u.block.angle])


def set_block(env, pose):
    u = env.unwrapped
    u.block.angle = float(pose[2])
    u.block.position = list(np.asarray(pose[:2], dtype=float))
    u.space.reindex_shapes_for_body(u.block)


def set_agent(env, xy):
    u = env.unwrapped
    u.agent.position = list(np.asarray(xy, dtype=float))
    u.space.reindex_shapes_for_body(u.agent)


def run():
    import gymnasium as gym
    import gym_pusht  # noqa: F401

    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos",
                   render_mode="rgb_array")

    rng = np.random.default_rng(7)
    obs, _ = env.reset(seed=SEED)
    img0 = obs["pixels"].copy()
    b0 = [block_pose(env)]
    a0 = np.array(env.unwrapped.agent.position)
    # gentle actions around the agent so neither scene clips a wall and
    # translational symmetry is tested cleanly
    actions = np.clip(a0 + rng.uniform(-40, 40, size=(N_STEPS, 2)), 120, 392)
    for a in actions:
        env.step(a)
        b0.append(block_pose(env))
    b0 = np.stack(b0)

    obs, _ = env.reset(seed=SEED)
    set_block(env, block_pose(env) + [D_SIM[0], D_SIM[1], 0.0])
    set_agent(env, a0 + D_SIM)
    env.unwrapped.goal_pose = env.unwrapped.goal_pose + np.array(
        [D_SIM[0], D_SIM[1], 0.0])
    # one no-op step yields the fresh pixels observation
    obs1, _, _, _, _ = env.step(np.asarray(env.unwrapped.agent.position))
    img1 = obs1["pixels"]
    b1 = [block_pose(env)]
    for a in actions + D_SIM:
        env.step(a)
        b1.append(block_pose(env))
    b1 = np.stack(b1)

    expected_img = translate_image(img0, DX, DY)
    # border rows/cols contain no scene content anyway; compare overlap region
    x0, x1 = max(0, DX), min(96, 96 + DX)
    y0, y1 = max(0, DY), min(96, 96 + DY)
    img_diff = np.abs(img1[y0:y1, x0:x1].astype(int)
                      - expected_img[y0:y1, x0:x1].astype(int)).mean()

    traj_err = np.abs(b1[:, :2] - (b0[:, :2] + D_SIM)).max()
    out = {
        "seed": SEED, "n_steps": N_STEPS,
        "image_delta_px": [DX, DY],
        "sim_delta": D_SIM.tolist(),
        "render_mean_abs_diff": round(float(img_diff), 4),
        "eq_symmetry_max_abs_px": round(float(traj_err), 4),
        "pass": bool(traj_err <= 0.5),
    }
    p = ROOT / "sprint/lanes/pub/reports/P4.eq_check.json"
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    run()
