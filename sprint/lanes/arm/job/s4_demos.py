"""S4 expert demonstration generation (CPU-only, privileged planner, RGB captured).

Two demo sets, each 100 qualified episodes via expert_data.generate_episode
(capture_rgb=True; qualification = the expert's own quality_gate, which requires
termination_reason == "stable_success" and replay verification):

  home : condition "home" — target fixed at origin.
  div  : target-only shift sampled i.i.d. uniform in the r<=40mm disk around the
         origin (inside the S2-passed feasible range; the only excluded cell was
         joint_x_p040, an object+goal co-shift — outside target-only DIV anyway).

Object-initial-pose distribution is seed-driven only (ExpertWorld.reset jitters
block x/y/yaw from np.random.default_rng(seed)); both sets iterate the SAME seed
sequence, so their object-init distributions are identical by construction.
Demo seeds use base 81000 — disjoint from eval seeds 61000-61049.

Args: SOURCE_ROOT PROJ_ROOT OUT_DIR --set home|div --shard K N [--block B]

Sharding: attempt slots are contiguous blocks of B seeds per shard
(BASE + k*B .. BASE + (k+1)*B - 1). The merge step (s4_merge.py / bash) takes
the first TARGET_N accepted demos across slots in seed order.
"""
import json, os, sys, time
from pathlib import Path

SRC, PROJ, OUT = map(Path, sys.argv[1:4])
argv = sys.argv[4:]
SET = SHARD = None
BLOCK = 25
i = 0
while i < len(argv):
    if argv[i] == "--set":
        SET = argv[i + 1]; i += 2
    elif argv[i] == "--shard":
        SHARD = (int(argv[i + 1]), int(argv[i + 2])); i += 3
    elif argv[i] == "--block":
        BLOCK = int(argv[i + 1]); i += 2
    else:
        raise SystemExit(f"unknown arg {argv[i]}")
assert SET in ("home", "div") and SHARD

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
from spatial.expert import ExpertWorld, expert_config
from spatial.expert_data import generate_episode, save_episode

GIT_SHA = "74363c3e2e69ff2e43dbcb2d9aa88a88f5adf4b0"
SEED_BASE = 81000          # disjoint from eval seeds 61000-61049
DIV_OFFSET_RNG = 91000     # independent stream for target-offset sampling
DISK_R_MM = 40.0
HOME_COND = {"id": "home", "kind": "home", "delta": [0.0, 0.0]}


def div_condition(i):
    """Deterministic uniform-in-disk target offset for attempt slot i (mm)."""
    rng = np.random.default_rng(DIV_OFFSET_RNG + i)
    r = DISK_R_MM * float(np.sqrt(rng.uniform()))
    a = float(rng.uniform(0, 2 * np.pi))
    dx, dy = r * np.cos(a) / 1000.0, r * np.sin(a) / 1000.0
    return {"id": f"div_{i:04d}", "kind": "target", "delta": [dx, dy]}


def js(o):
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(str(type(o)))


def main():
    k, _n = SHARD
    seeds = range(SEED_BASE + k * BLOCK, SEED_BASE + (k + 1) * BLOCK)
    run = OUT / SET
    rows_path = OUT / f"rows_{SET}_shard{k}.jsonl"
    c = expert_config()
    world = ExpertWorld()
    t0 = time.time()
    n_attempt = n_ok = 0
    with rows_path.open("w") as f:
        for i, seed in enumerate(seeds):
            slot = k * BLOCK + i
            cond = HOME_COND if SET == "home" else div_condition(slot)
            job = {"condition": cond, "seed": seed, "split": "train"}
            n_attempt += 1
            try:
                trace, meta, gate = generate_episode(world, job, c, capture_rgb=True)
            except Exception as e:
                rec = {"set": SET, "seed": seed, "condition": cond,
                       "error": f"{type(e).__name__}: {e}", "accepted": False}
                f.write(json.dumps(rec, default=js) + "\n"); f.flush()
                continue
            if gate.get("accepted"):
                row = save_episode(run, job, trace, meta, gate, c)
                n_ok += 1
                rec = {"set": SET, "seed": seed, "condition": cond, "accepted": True,
                       "id": row["id"], "path": row["path"], "sha256": row["sha256"],
                       "frames": row["frames"], "wall_s": meta["wall_s"],
                       "termination_reason": meta["termination_reason"],
                       "quality": gate}
            else:
                rec = {"set": SET, "seed": seed, "condition": cond, "accepted": False,
                       "termination_reason": meta["termination_reason"], "quality": gate}
            f.write(json.dumps(rec, default=js) + "\n"); f.flush()
    summary = {"set": SET, "shard": k, "block": BLOCK, "attempts": n_attempt,
               "accepted": n_ok, "wall_s": round(time.time() - t0, 1),
               "seed_range": [SEED_BASE + k * BLOCK, SEED_BASE + (k + 1) * BLOCK - 1],
               "git_sha": GIT_SHA, "expert_config": c}
    (OUT / f"summary_{SET}_shard{k}.json").write_text(json.dumps(summary, indent=1, default=js))
    print(json.dumps(summary, default=js), flush=True)
    world.close()


main()
