#!/usr/bin/env python3
"""P3 diagnostic scan driver: 49 conditions x 100 seeds x public weights.

Conditions: "home" + every (kind, dir, amp) in displacement.CONDITIONS
(3 kinds x 4 dirs x 4 amps = 48). For each policy, loads weights once and
sweeps every condition over the frozen eval_seeds.json set; each condition
writes rows/P3.<policy>.c<NN>.<kind>.jsonl.gz immediately (crash-resumable:
existing files are skipped).

Throughput test: --episodes N --conditions K runs K conditions x N seeds
only, printing an extrapolated total wall estimate.

Env deps identical to run_p1 (lerobot@3c0a209 on LEROBOT_SRC or sys.path).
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

from displacement import CONDITIONS  # noqa: E402
from run_displacement import run  # noqa: E402
from run_p1 import patched_policy_dir  # noqa: E402

ALL_CONDITIONS = [{"kind": None, "delta": (0.0, 0.0), "label": "home"}] + [
    {"kind": c["kind"], "delta": (c["dir"][0] * c["amp"], c["dir"][1] * c["amp"]),
     "label": f"{c['kind']}_{c['dir'][0]:+d}_{c['dir'][1]:+d}_{c['amp']}"}
    for c in CONDITIONS
]


def load_policy(policy_id: str, device: str):
    import torch
    from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.common.policies.vqbet.modeling_vqbet import VQBeTPolicy
    policy_cls = VQBeTPolicy if "vqbet" in policy_id else DiffusionPolicy
    policy = policy_cls.from_pretrained(patched_policy_dir(policy_id))
    policy.eval().to(device)
    torch.manual_seed(0)
    np.random.seed(0)
    return policy


def cond_file(out_dir: Path, policy_id: str, ix: int, label: str) -> Path:
    short = policy_id.split("/")[-1]
    return out_dir / "rows" / f"P3.{short}.c{ix:02d}.{label}.jsonl.gz"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policies", default="lerobot/diffusion_pusht,lerobot/vqbet_pusht")
    p.add_argument("--seeds_file", default="eval_seeds.json")
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--platform", default="gym_pusht")
    p.add_argument("--git_sha", default="unknown")
    p.add_argument("--out_dir", default=".")
    p.add_argument("--traj_dir", default=None,
                   help="if set, per-condition trajectory npz go here")
    p.add_argument("--episodes", type=int, default=0,
                   help="cap seeds per condition (throughput test)")
    p.add_argument("--conditions", type=int, default=0,
                   help="cap number of conditions (throughput test)")
    a = p.parse_args()

    seeds = json.loads(Path(a.seeds_file).read_text())
    if a.episodes:
        seeds = seeds[: a.episodes]
    conds = ALL_CONDITIONS[: a.conditions] if a.conditions else ALL_CONDITIONS
    out_dir = Path(a.out_dir)
    (out_dir / "rows").mkdir(parents=True, exist_ok=True)

    n_total = len(seeds) * len(ALL_CONDITIONS)
    t0 = time.time()
    done_eps = 0
    for policy_id in a.policies.split(","):
        policy_id = policy_id.strip()
        short = policy_id.split("/")[-1]
        policy = load_policy(policy_id, a.device)
        for ix, cond in enumerate(conds):
            f = cond_file(out_dir, policy_id, ix, cond["label"])
            if f.exists():
                done_eps += len(seeds)
                print(f"skip {f.name} (exists)", flush=True)
                continue
            t_c = time.time()
            traj = None
            if a.traj_dir:
                traj = str(Path(a.traj_dir) / f"{short}_{cond['label']}.npz")
            recs = run(policy_id, seeds, cond["kind"], np.asarray(cond["delta"]),
                       a.batch_size, a.device, None, traj, a.platform,
                       a.git_sha, f"p3-{short}-c{ix:02d}", "PUBLIC", None,
                       policy=policy)
            Path(f).parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(f, "wt") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            done_eps += len(recs)
            dt = time.time() - t_c
            rate = len(recs) / dt
            est = (time.time() - t0) / done_eps * n_total
            print(f"{short} c{ix:02d} {cond['label']}: {len(recs)} eps "
                  f"{dt:.0f}s ({rate:.1f} eps/s); "
                  f"est total {est / 3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
