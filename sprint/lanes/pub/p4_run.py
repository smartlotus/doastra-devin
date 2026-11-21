#!/usr/bin/env python3
"""P4 main run: train {CTRL,INV,EQ} x {0,1,2} at the pilot-chosen step count.

Reuses the pilot's CTRL_0 checkpoint (identical arm/seed/steps). Saves each
model under /content/pub/ckpt/<ARM>_<seed>/{model,train_log.json}. Skips a
model whose model/ dir already exists (crash-resumable).
Run inside a blocking `colab exec` cell (kernel-busy keepalive).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

PUB = Path("/content/pub")
ARMS = ("CTRL", "INV", "EQ")
SEEDS = (0, 1, 2)


def main():
    steps = json.loads((PUB / "pilot/PILOT.json").read_text())["chosen_steps"]
    assert steps, "pilot did not choose a step count"
    src = PUB / f"pilot/CTRL_0_s{steps}"
    dst = PUB / "ckpt/CTRL_0"
    if src.is_dir() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        print(f"reused pilot checkpoint -> {dst}", flush=True)
    for arm in ARMS:
        for seed in SEEDS:
            out = PUB / f"ckpt/{arm}_{seed}"
            if (out / "model").is_dir():
                print(f"skip {arm}_{seed} (exists)", flush=True)
                continue
            print(f"train {arm}_{seed} steps={steps}", flush=True)
            subprocess.run(
                ["env", "LEROBOT_SRC=/content/lerobot-old",
                 sys.executable, "p4_train.py",
                 "--arm", arm, "--train_seed", str(seed),
                 "--steps", str(steps), "--out_dir", str(out)],
                cwd=PUB, check=True)
    print("P4_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
