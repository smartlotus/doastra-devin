#!/usr/bin/env python3
"""M2 eval: joint displacement — EQ14 x joint 72px x4dirs x 100 seeds.

Conditions identical to P3's diffusion_max set; default DDPM-100 sampling
(architect ruling 2026-11-21: no DDIM-10, no sampler checks).

    python3 run_p5.py --models "CTRL_0=/content/pub/ckpt/20000/CTRL_0/model,..."
arm label: 20k models -> CTRL/INV/EQ, 500-step -> CTRL_S500/INV_S500/EQ_S500
(--arms "CTRL_S500,..." optional; default = leading arm token of model name).
Rows: rows/P5.diffusion_pusht.<ARM>.s<seed>.c<NN>.<label>.jsonl.gz,
crash-resumable per cell.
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
sys.path.insert(0, "/content/pub")

from run_displacement import run  # noqa: E402
from run_p3 import HOME, cond_label, load_policy  # noqa: E402
from displacement import DIRECTIONS  # noqa: E402

CELLS = [  # no HOME: baselines already in P7 rows
    {"kind": "joint", "delta": (d[0] * amp, d[1] * amp),
     "label": cond_label("joint", d, amp)}
    for amp in (72,) for d in DIRECTIONS
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", required=True,
                   help="comma list NAME=CKPT_DIR (name like CTRL_1 or INV_S500_0)")
    p.add_argument("--seeds_file", default="eval_seeds.json")
    p.add_argument("--batch_size", type=int, default=50)
    p.add_argument("--device", default="cuda")
    p.add_argument("--platform", default="gym_pusht")
    p.add_argument("--git_sha", default="unknown")
    p.add_argument("--out_dir", default=".")
    p.add_argument("--episodes", type=int, default=0)
    p.add_argument("--conditions", type=int, default=0)
    p.add_argument("--traj_dir", default=None)
    p.add_argument("--package", default="M2")
    a = p.parse_args()

    seeds = json.loads(Path(a.seeds_file).read_text())
    if a.episodes:
        seeds = seeds[: a.episodes]
    out_dir = Path(a.out_dir)
    (out_dir / "rows").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for spec in a.models.split(","):
        name, ckpt = spec.split("=", 1)
        parts = name.split("_")
        seed = int(parts[-1])
        arm = "_".join(parts[:-1])          # CTRL | INV | EQ | *_S500
        policy = load_policy(ckpt, a.device)
        conds = CELLS[: a.conditions] if a.conditions else CELLS
        for ix, cond in enumerate(conds):
            f = (out_dir / "rows"
                 / f"{a.package}.diffusion_pusht.{arm}.s{seed}.c{ix:02d}."
                   f"{cond['label']}.jsonl.gz")
            if f.exists():
                print(f"skip {f.name} (exists)", flush=True)
                continue
            t_c = time.time()
            traj = (str(Path(a.traj_dir) /
                        f"{a.package}.{arm}.s{seed}.c{ix:02d}.{cond['label']}.npz")
                    if a.traj_dir else None)
            recs = run("lerobot/diffusion_pusht", seeds, cond["kind"],
                       np.asarray(cond["delta"]), a.batch_size, a.device,
                       None, traj, a.platform, a.git_sha,
                       f"{a.package.lower()}-{name}-c{ix:02d}", arm, seed, policy=policy)
            with gzip.open(f, "wt") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            dt = time.time() - t_c
            print(f"{name} c{ix:02d} {cond['label']}: {len(recs)} eps "
                  f"{dt:.0f}s, elapsed {(time.time() - t0) / 60:.0f}min",
                  flush=True)
    print(f"TOTAL elapsed {(time.time() - t0) / 3600:.2f}h", flush=True)


if __name__ == "__main__":
    main()
