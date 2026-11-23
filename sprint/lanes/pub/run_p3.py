#!/usr/bin/env python3
"""P3 diagnostic scan driver (architect-rescoped 2026-11-20 to fit the 20 CU cap).

Sets (see BRIEF P3):
- vqbet_full: lerobot/vqbet_pusht over home + all 48 conditions.
- diffusion_max: lerobot/diffusion_pusht (default sampling) over home +
  goal-only and joint at the max amplitude (72 px) x 4 directions = 9 cells.
- diffusion_ddim10_home: same weights patched to DDIM/10 inference steps,
  home only (fast-sampler qualification; arm="PUBLIC_DDIM10").

Each condition writes rows/P3.<policy>.<arm>.c<NN>.<label>.jsonl.gz right
after finishing (crash-resumable: existing files are skipped).

--episodes N --conditions K cap the sweep for throughput tests.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

LEROBOT_SRC = os.environ.get("LEROBOT_SRC", "/content/lerobot-old")
if os.path.isdir(LEROBOT_SRC) and LEROBOT_SRC not in sys.path:
    sys.path.insert(0, LEROBOT_SRC)

from displacement import AMPLITUDES, CONDITIONS, DIRECTIONS  # noqa: E402
from run_displacement import run  # noqa: E402
from run_p1 import patched_policy_dir  # noqa: E402

HOME = {"kind": None, "delta": (0.0, 0.0), "label": "home"}


def cond_label(kind, d, amp):
    return f"{kind}_{d[0]:+d}_{d[1]:+d}_{amp}"


ALL = [HOME] + [
    {"kind": c["kind"], "delta": (c["dir"][0] * c["amp"], c["dir"][1] * c["amp"]),
     "label": cond_label(c["kind"], c["dir"], c["amp"])}
    for c in CONDITIONS
]

MAX_AMP = max(AMPLITUDES)
MAX_CELLS = [
    {"kind": k, "delta": (d[0] * MAX_AMP, d[1] * MAX_AMP),
     "label": cond_label(k, d, MAX_AMP)}
    for k in ("goal", "joint") for d in DIRECTIONS
]

DDIM10 = {"num_inference_steps": 10, "noise_scheduler_type": "DDIM"}

# P3b: every displaced cell diffusion_max did not run — all object cells
# (incl. max amplitude) plus goal/joint at the non-max amplitudes.
P3B_CELLS = [
    {"kind": c["kind"], "delta": (c["dir"][0] * c["amp"], c["dir"][1] * c["amp"]),
     "label": cond_label(c["kind"], c["dir"], c["amp"])}
    for c in CONDITIONS
    if not (c["kind"] in ("goal", "joint") and c["amp"] == MAX_AMP)
]

SETS = {
    "vqbet_full": {"policy": "lerobot/vqbet_pusht", "arm": "PUBLIC",
                   "conds": ALL},
    "diffusion_max": {"policy": "lerobot/diffusion_pusht", "arm": "PUBLIC",
                      "conds": [HOME] + MAX_CELLS},
    "diffusion_p3b": {"policy": "lerobot/diffusion_pusht", "arm": "PUBLIC",
                      "conds": P3B_CELLS},
    "diffusion_ddim10_home": {"policy": "lerobot/diffusion_pusht",
                              "arm": "PUBLIC_DDIM10", "conds": [HOME],
                              "cfg_patch": DDIM10},
}


def load_policy(policy_id: str, device: str, cfg_patch=None):
    import torch
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.common.policies.vqbet.modeling_vqbet import VQBeTPolicy
    policy_cls = VQBeTPolicy if "vqbet" in policy_id else DiffusionPolicy
    policy = policy_cls.from_pretrained(
        patched_policy_dir(policy_id, cfg_patch))
    policy.eval().to(device)
    torch.manual_seed(0)
    np.random.seed(0)
    return policy


def cond_file(out_dir: Path, policy_id: str, arm: str, ix: int,
              label: str, package: str = "P3") -> Path:
    short = policy_id.split("/")[-1]
    return (out_dir / "rows"
            / f"{package}.{short}.{arm}.c{ix:02d}.{label}.jsonl.gz")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sets", default="vqbet_full,diffusion_max,"
                                   "diffusion_ddim10_home")
    p.add_argument("--seeds_file", default="eval_seeds.json")
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--platform", default="gym_pusht")
    p.add_argument("--git_sha", default="unknown")
    p.add_argument("--out_dir", default=".")
    p.add_argument("--traj_dir", default=None)
    p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--package", default="P3")
    p.add_argument("--conditions", type=int, default=0)
    p.add_argument("--policy_override", default=None,
                   help="eval a local checkpoint dir (P4 pilot) instead of "
                        "the set's hub id")
    a = p.parse_args()

    seeds = json.loads(Path(a.seeds_file).read_text())
    if a.episodes:
        seeds = seeds[: a.episodes]
    out_dir = Path(a.out_dir)
    (out_dir / "rows").mkdir(parents=True, exist_ok=True)

    n_done = 0
    t0 = time.time()
    for name in a.sets.split(","):
        spec = SETS[name.strip()]
        conds = spec["conds"]
        if a.conditions:
            conds = conds[: a.conditions]
        policy = load_policy(a.policy_override or spec["policy"], a.device,
                             spec.get("cfg_patch"))
        for ix, cond in enumerate(conds):
            f = cond_file(out_dir, spec["policy"], spec["arm"], ix,
                          cond["label"], a.package)
            if f.exists():
                print(f"skip {f.name} (exists)", flush=True)
                continue
            t_c = time.time()
            traj = (str(Path(a.traj_dir) / f"{name}_{cond['label']}.npz")
                    if a.traj_dir else None)
            recs = run(spec["policy"], seeds, cond["kind"],
                       np.asarray(cond["delta"]), a.batch_size, a.device,
                       None, traj, a.platform, a.git_sha,
                       f"p3-{name}-c{ix:02d}", spec["arm"], None,
                       policy=policy)
            with gzip.open(f, "wt") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            n_done += len(recs)
            dt = time.time() - t_c
            print(f"{name} c{ix:02d} {cond['label']}: {len(recs)} eps "
                  f"{dt:.0f}s ({len(recs) / dt:.2f} eps/s), "
                  f"elapsed {(time.time() - t0) / 60:.0f}min", flush=True)
    print(f"TOTAL {n_done} eps {(time.time() - t0) / 3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
