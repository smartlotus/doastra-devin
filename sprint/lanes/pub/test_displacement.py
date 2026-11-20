#!/usr/bin/env python3
"""P2 unit tests for the displacement wrapper (CPU, no policy weights)."""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, os.environ.get("LEROBOT_SRC", "/tmp/lerobot-old"))

from displacement import (  # noqa: E402
    AMPLITUDES, CONDITIONS, DIRECTIONS, KINDS, SUCCESS_THRESHOLD,
    DisplacedPushTEnv, coverage, feasible_conditions, screen_seeds,
)

GYM_KW = dict(obs_type="state", render_mode="rgb_array")
SEED = 4242
DELTA = np.array([48.0, 0.0])


def _run_actions(env, seed, actions):
    obs, info = env.reset(seed=seed)
    out = {"block_pose": [np.asarray(info["block_pose"])],
           "agent_pos": [np.asarray(info["pos_agent"])],
           "obs": [np.asarray(obs).ravel()]}
    for a in actions:
        obs, _, term, _, info = env.step(a)
        out["obs"].append(np.asarray(obs).ravel())
        out["block_pose"].append(np.asarray(info["block_pose"]))
        out["agent_pos"].append(np.asarray(info["pos_agent"]))
    return out


def test_zero_delta_identical():
    actions = [np.array([256.0, 256.0]), np.array([300.0, 200.0]),
               np.array([100.0, 400.0])]
    base = _run_actions(DisplacedPushTEnv(**GYM_KW), SEED, actions)
    for kind in ("object", "goal", "joint", "home"):
        d = _run_actions(DisplacedPushTEnv(
            kind=kind, delta=(0.0, 0.0), **GYM_KW), SEED, actions)
        for k in ("obs", "block_pose", "agent_pos"):
            for i, (x, y) in enumerate(zip(base[k], d[k])):
                assert np.array_equal(x, y), (kind, k, i)


def test_object_shift_moves_block_only():
    env = DisplacedPushTEnv(kind="object", delta=DELTA, **GYM_KW)
    _, info = env.reset(seed=SEED)
    ref = DisplacedPushTEnv(kind="home", **GYM_KW)
    _, rinfo = ref.reset(seed=SEED)
    assert np.allclose(info["block_pose"][:2],
                       np.asarray(rinfo["block_pose"][:2]) + DELTA)
    assert np.allclose(info["block_pose"][2], rinfo["block_pose"][2])
    assert np.allclose(env.unwrapped.goal_pose, ref.unwrapped.goal_pose)


def test_goal_shift_moves_goal_only():
    env = DisplacedPushTEnv(kind="goal", delta=DELTA, **GYM_KW)
    _, info = env.reset(seed=SEED)
    ref = DisplacedPushTEnv(kind="home", **GYM_KW)
    _, rinfo = ref.reset(seed=SEED)
    assert np.allclose(env.unwrapped.goal_pose[:2],
                       ref.unwrapped.goal_pose[:2] + DELTA)
    assert np.allclose(info["block_pose"], rinfo["block_pose"])


def test_joint_shift_moves_both():
    env = DisplacedPushTEnv(kind="joint", delta=DELTA, **GYM_KW)
    _, info = env.reset(seed=SEED)
    ref = DisplacedPushTEnv(kind="home", **GYM_KW)
    _, rinfo = ref.reset(seed=SEED)
    assert np.allclose(info["block_pose"][:2],
                       np.asarray(rinfo["block_pose"][:2]) + DELTA)
    assert np.allclose(env.unwrapped.goal_pose[:2],
                       ref.unwrapped.goal_pose[:2] + DELTA)


def test_shift_is_exact():
    # finding: a physics settle step after displacement perturbed the shift
    env = DisplacedPushTEnv(kind="object", delta=[24.0, 0.0], **GYM_KW)
    _, info = env.reset(seed=SEED)
    ref = DisplacedPushTEnv(kind="home", **GYM_KW)
    _, rinfo = ref.reset(seed=SEED)
    moved = np.asarray(info["block_pose"][:2]) - np.asarray(rinfo["block_pose"][:2])
    assert np.allclose(moved, [24.0, 0.0], atol=1e-6)


def test_coverage_oracle_matches_slow():
    env = DisplacedPushTEnv(kind="home", **GYM_KW)
    env.reset(seed=SEED)
    from displacement import CoverageOracle, coverage
    oracle = CoverageOracle(env)
    rng = np.random.RandomState(0)
    for _ in range(30):
        bp = [rng.uniform(100, 400, 2).tolist() + [rng.uniform(-np.pi, np.pi)]]
        bp = bp[0]
        gp = list(env.unwrapped.goal_pose)
        gp = [gp[0] + rng.uniform(-60, 60), gp[1] + rng.uniform(-60, 60), gp[2]]
        assert abs(oracle.coverage(bp, gp) - coverage(env, bp, gp)) < 1e-9


def test_unscreened_seed_marks_invalid(tmp_path=None):
    # a seed/condition outside the screened set must land valid=False
    import tempfile
    from run_displacement import run

    class Stub:
        def reset(self):
            pass

        def select_action(self, obs):
            import torch
            n = next(iter(obs.values())).shape[0]
            return torch.rand(n, 2) * 512

    out = Path(tempfile.mkdtemp()) / "rows.jsonl"
    recs = run("stub", [3001], "object", np.array([0.0, 72.0]),
               1, "cpu", str(out), None, "gym_pusht", "test", "t",
               "PUBLIC", None, horizon=5, policy=Stub())
    assert recs[0]["valid"] is False


def test_never_terminates():
    env = DisplacedPushTEnv(kind="home", **GYM_KW)
    env.reset(seed=SEED)
    u = env.unwrapped
    u.block.angle = float(u.goal_pose[2])      # angle first: it rotates
    u.block.position = list(u.goal_pose[:2])   # about the CoG
    u.space.step(u.dt)
    assert u._get_coverage() > SUCCESS_THRESHOLD
    _, _, terminated, _, info = env.step(np.array([256.0, 256.0]))
    assert terminated is False
    assert info["is_success"] is True  # raw env signal still recorded


def test_coverage_oracle_matches_env():
    env = DisplacedPushTEnv(kind="home", **GYM_KW)
    env.reset(seed=SEED)
    u = env.unwrapped
    for pose in [[100.0, 100.0, 0.0], [256.0, 256.0, np.pi / 4],
                 [200.0, 300.0, -1.0]]:
        u.block.angle = pose[2]  # angle first (rotates about CoG)
        u.block.position = list(pose[:2])
        assert np.isclose(coverage(env, pose, u.goal_pose),
                          u._get_coverage())


def test_goal_shift_visible_in_render(out_dir=Path(__file__).parent / "reports"):
    env_a = DisplacedPushTEnv(kind="home", obs_type="pixels_agent_pos",
                              render_mode="rgb_array")
    env_a.reset(seed=SEED)
    img_a = env_a.render()
    env_b = DisplacedPushTEnv(kind="goal", delta=[72.0, 0.0],
                              obs_type="pixels_agent_pos",
                              render_mode="rgb_array")
    env_b.reset(seed=SEED)
    img_b = env_b.render()
    assert img_a.shape == img_b.shape
    diff = np.abs(img_a.astype(int) - img_b.astype(int)).sum(-1) > 30
    ys, xs = np.where(diff)
    assert diff.sum() > 100
    assert xs.mean() > img_a.shape[1] / 2  # goal moved +x
    import cv2
    out_dir.mkdir(parents=True, exist_ok=True)
    gap = np.full((img_a.shape[0], 8, 3), 200, np.uint8)
    cv2.imwrite(str(out_dir / "P2_goal_shift.png"),
                cv2.cvtColor(
                    np.concatenate([img_a, gap, img_b], axis=1),
                    cv2.COLOR_RGB2BGR))


def test_seed_screening():
    env = DisplacedPushTEnv(kind="home", **GYM_KW)
    seeds, rejected = screen_seeds(env, n_needed=5, base=3000)
    assert len(seeds) == 5
    for s in seeds:
        env.reset(seed=s)
        assert len(feasible_conditions(env)) == len(CONDITIONS)
    # determinism
    seeds2, rejected2 = screen_seeds(env, n_needed=5, base=3000)
    assert seeds == seeds2 and rejected == rejected2


def test_record_smoke(tmp_path):
    from run_displacement import run

    class Stub:
        def reset(self):
            pass

        def select_action(self, obs):
            import torch
            n = next(iter(obs.values())).shape[0]
            return torch.rand(n, 2) * 512

    out = tmp_path / "rows.jsonl"
    recs = run("stub", [3000, 3001], "joint", np.array([24.0, 0.0]),
               2, "cpu", str(out), None, "gym_pusht", "test", "t",
               "PUBLIC", None, horizon=20, policy=Stub())
    rows = [json.loads(l) for l in open(out)]
    assert len(rows) == 2 == len(recs)
    for r in rows:
        assert r["horizon"] == 20 and r["kind"] == "joint"
        assert r["g"] == [24.0, 0.0] and r["object_shift"] == [24.0, 0.0]
        assert len(r["block_pose_end"]) == 3 and len(r["endpoint"]) == 2


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            try:
                import inspect
                if "tmp_path" in inspect.signature(fn).parameters:
                    import tempfile
                    fn(Path(tempfile.mkdtemp()))
                else:
                    fn()
                print(f"PASS {name}")
            except Exception as e:
                print(f"FAIL {name}: {type(e).__name__}: {e}")
                raise
    print("all tests passed")
