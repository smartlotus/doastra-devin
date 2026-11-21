#!/usr/bin/env python3
"""P4 main run: train selected models at a given step count.

    python3 p4_run.py --steps 20000 --models CTRL_0,CTRL_1,CTRL_2

Saves each model under /content/pub/ckpt/<STEPS>/<ARM>_<seed>/ (e.g.
ckpt/20000/EQ_1, ckpt/500/CTRL_0). The pilot's CTRL_0_s500 checkpoint is
reused for ckpt/500/CTRL_0. Skips a model whose model/ dir already exists
(crash-resumable). Run inside a blocking `colab exec` cell (keepalive).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PUB = Path("/content/pub")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--models", default="CTRL_0,CTRL_1,CTRL_2,"
                                       "INV_0,INV_1,INV_2,"
                                       "EQ_0,EQ_1,EQ_2")
    a = p.parse_args()

    for m in a.models.split(","):
        arm, seed = m.split("_")
        out = PUB / f"ckpt/{a.steps}/{arm}_{seed}"
        if (out / "model").is_dir() and (out / "train_log.json").exists():
            print(f"skip {m} (exists)", flush=True)
            continue
        if a.steps == 500 and m == "CTRL_0":
            src = PUB / "pilot/CTRL_0_s500"
            if src.is_dir():
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, out)
                print(f"reused pilot checkpoint -> {out}", flush=True)
                continue
        print(f"train {m} steps={a.steps}", flush=True)
        subprocess.run(
            ["env", "LEROBOT_SRC=/content/lerobot-old",
             sys.executable, "p4_train.py",
             "--arm", arm, "--train_seed", seed,
             "--steps", str(a.steps), "--out_dir", str(out)],
            cwd=PUB, check=True)
    print("P4_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
