"""S2 expert feasibility audit (CPU-only, no policy, no rendering).

Runs the privileged simulation expert (spatial.expert.ShootingExpert via
expert_data.generate_episode, capture_rgb=False) over the audit grid:
  home + target_{x,y} +-20/+-40 mm + joint_{x,y} +-20/+-40 mm  (17 cells)
x SEEDS_PER_CELL paired reset seeds. Success = termination_reason ==
"stable_success" (pos_tol+yaw_tol reached AND held for hold_steps in live
physics — the expert's own qualification criterion).

Args: SOURCE_ROOT PROJ_ROOT OUT_DIR --shard K N --pilot [count]

Deterministic: planner rng is seeded per (job seed, primitive) inside
generate_episode; shards partition jobs, not randomness.
"""
import json, os, sys, time
from pathlib import Path

SRC, PROJ, OUT = map(Path, sys.argv[1:4])
argv = sys.argv[4:]
SHARD = (0, 1)
PILOT = None
i = 0
while i < len(argv):
    if argv[i] == "--shard":
        SHARD = (int(argv[i + 1]), int(argv[i + 2])); i += 3
    elif argv[i] == "--pilot":
        PILOT = int(argv[i + 1]); i += 2
    else:
        raise SystemExit(f"unknown arg {argv[i]}")

# check_runtime() requires every cache/env dir inside ROOT and cwd == ROOT.
RT = PROJ / ".runtime"
for k, v in {
    "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HF_DATASETS_CACHE": "hf/datasets",
    "TORCH_HOME": "cache/torch", "TORCH_EXTENSIONS_DIR": "torch_ext",
    "MPLCONFIGDIR": "mpl", "XDG_CACHE_HOME": "cache", "TEMP": "tmp", "TMP": "tmp",
    "TMPDIR": "tmp", "CUDA_CACHE_PATH": "cuda_cache", "NUMBA_CACHE_DIR": "numba",
}.items():
    (RT / v).mkdir(parents=True, exist_ok=True)
    os.environ[k] = str(RT / v)
os.environ["HF_HUB_OFFLINE"] = "1"
os.chdir(PROJ)
sys.path.insert(0, str(SRC / "work/pushT-so100/src"))
sys.path.insert(0, str(PROJ / "src"))
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np

import spatial.core as core
core.SOURCE = SRC
from spatial.core import conditions
from spatial.expert import expert_config
from spatial.expert_data import generate_episode
from spatial.expert import ExpertWorld

GIT_SHA = "74363c3e2e69ff2e43dbcb2d9aa88a88f5adf4b0"
SEEDS_PER_CELL = 10
SEED_BASE = 51000

AUDIT_CELLS = (
    ["home"]
    + [f"target_{a}_{s}{m:03d}" for a in "xy" for m in (20, 40) for s in ("m", "p")]
    + [f"joint_{a}_{s}{m:03d}" for a in "xy" for m in (20, 40) for s in ("m", "p")]
)


def js(o):
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(str(type(o)))


def main():
    lookup = {c["id"]: c for c in conditions()}
    missing = [c for c in AUDIT_CELLS if c not in lookup]
    if missing:
        raise SystemExit(f"condition ids missing from spatial.core.conditions(): {missing}")
    jobs = [{"condition": lookup[cell], "seed": SEED_BASE + s, "split": "development"}
            for cell in AUDIT_CELLS for s in range(SEEDS_PER_CELL)]
    jobs = [j for k, j in enumerate(jobs) if k % SHARD[1] == SHARD[0]]
    if PILOT is not None:
        jobs = jobs[:PILOT]
    c = expert_config()
    world = ExpertWorld()
    rows = []
    suffix = f"_p{SHARD[0]}of{SHARD[1]}" + ("_pilot" if PILOT is not None else "")
    ef = open(OUT / f"s2_episodes{suffix}.jsonl", "w")
    try:
        for n, job in enumerate(jobs):
            t0 = time.perf_counter()
            trace, meta, gate = generate_episode(world, job, c, capture_rgb=False)
            wall = time.perf_counter() - t0
            dxy = np.asarray(trace["dxy"])
            yaw = np.asarray(trace["yaw_error_deg"])
            in_tol = (dxy <= c["pos_tol"]) & (yaw <= c["yaw_tol_deg"])
            row = {
                "platform": "so100_mujoco",
                "run_id": "s2_expert_audit",
                "git_sha": GIT_SHA,
                "policy_id": "EXPERT_PRIVILEGED",
                "arm": "EXPERT",
                "train_seed": None,
                "cell": job["condition"]["id"],
                "kind": job["condition"]["kind"],
                "g": list(job["condition"]["delta"]) if job["condition"]["kind"] in ("target", "joint") else [0.0, 0.0],
                "object_shift": list(job["condition"]["delta"]) if job["condition"]["kind"] in ("object", "joint") else [0.0, 0.0],
                "reset_seed": job["seed"],
                "valid": not meta["initial_success"],
                "termination_reason": meta["termination_reason"],
                "success": meta["termination_reason"] == "stable_success",
                "steps": int(len(trace["action_xy"])),
                "wall_s": round(wall, 3),
                "planning_rollouts": meta["planning_rollouts"],
                "n_plans": len(meta["plans"]),
                "initial_success": bool(meta["initial_success"]),
                "hit_ever": bool(in_tol.any()),
                "t_first": int(np.argmax(in_tol)) if in_tol.any() else None,
                "final_dxy": float(dxy[-1]),
                "final_yaw_error_deg": float(yaw[-1]),
                "min_dxy": float(dxy.min()),
                "replay_max_error": meta["replay_max_error"],
                "gate_reasons": [r for r in gate["reasons"]
                                 if r not in ("rgb_not_captured", "replay_unverified")],
            }
            rows.append(row)
            ef.write(json.dumps(row, default=js) + "\n")
            ef.flush()
            print(f"[s2] {n+1}/{len(jobs)} {row['cell']} seed={job['seed']} "
                  f"{row['termination_reason']} steps={row['steps']} "
                  f"wall={wall:.1f}s rollouts={row['planning_rollouts']}", flush=True)
    finally:
        world.close()
        ef.close()
    # per-cell rollup for this shard (full merge happens in the driver)
    cells = {}
    for r in rows:
        cset = cells.setdefault(r["cell"], {"n": 0, "success": 0, "wall_s": 0.0})
        cset["n"] += 1
        cset["success"] += int(r["success"])
        cset["wall_s"] += r["wall_s"]
    summ = {"shard": list(SHARD), "pilot": PILOT, "episodes": len(rows),
            "wall_s_total": sum(r["wall_s"] for r in rows), "cells": cells,
            "env": {"python": sys.version.split()[0],
                    "mujoco": __import__("mujoco").__version__,
                    "numpy": np.__version__}}
    (OUT / f"s2_summary{suffix}.json").write_text(json.dumps(summ, indent=1, default=js))
    print(json.dumps(summ, indent=1, default=js), flush=True)


main()
