#!/usr/bin/env python3
"""P4 pilot: pick the fine-tune step count (WORKORDERS P4).

Trains CTRL/train_seed 0 at ascending candidate step counts; after each,
evals home on the frozen 100 eval seeds via run_p3 --policy_override and
counts hit_home_first. Stops at the smallest steps within 5pp of the
public diffusion home rate measured on the same seeds (P3: 67/100 -> >=62).
Writes pilot/PILOT.json incrementally; prints CHOSEN_STEPS=<n>.

Run inside a blocking `colab exec` cell (kernel-busy keepalive).
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
import time
from pathlib import Path

PUB = Path("/content/pub")
PUBLIC_HOME_FIRST = 67          # P3 home cell, diffusion_pusht PUBLIC
TARGET = PUBLIC_HOME_FIRST - 5  # within 5pp
STEP_CANDIDATES = [500, 1000, 2000, 4000, 8000]

RES = Path(PUB / "pilot/PILOT.json")


def record(**kw):
    prev = json.loads(RES.read_text()) if RES.exists() else {}
    prev.update(kw)
    RES.parent.mkdir(parents=True, exist_ok=True)
    RES.write_text(json.dumps(prev, indent=1))
    print("PILOT", json.dumps(kw), flush=True)


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    t = time.time()
    r = subprocess.run(cmd, cwd=PUB)
    return r.returncode, time.time() - t


def home_first(out_dir: Path) -> int:
    f = out_dir / "rows/P3.diffusion_pusht.PUBLIC.c00.home.jsonl.gz"
    return sum(json.loads(l)["hit_home_first"]
               for l in gzip.open(f))


def main():
    env_prefix = ["env", "LEROBOT_SRC=/content/lerobot-old"]
    py = sys.executable
    for steps in STEP_CANDIDATES:
        ckpt = PUB / f"pilot/CTRL_0_s{steps}"
        rc, dt = sh(env_prefix + [py, "p4_train.py", "--arm", "CTRL",
                                  "--train_seed", "0", "--steps", str(steps),
                                  "--out_dir", str(ckpt)])
        if rc != 0:
            record(failed={"steps": steps, "phase": "train"})
            sys.exit(f"train failed rc={rc}")
        eval_dir = PUB / f"pilot/eval_s{steps}"
        rc, dt2 = sh(env_prefix + [py, "run_p3.py", "--sets", "diffusion_max",
                                   "--conditions", "1",
                                   "--policy_override", str(ckpt / "model"),
                                   "--out_dir", str(eval_dir)])
        if rc != 0:
            record(failed={"steps": steps, "phase": "eval"})
            sys.exit(f"eval failed rc={rc}")
        n = home_first(eval_dir)
        record(**{f"s{steps}": {"train_s": round(dt), "eval_s": round(dt2),
                                "home_first": n, "n": 100}})
        if n >= TARGET:
            record(chosen_steps=steps)
            print(f"CHOSEN_STEPS={steps}", flush=True)
            return
    record(chosen_steps=None)
    print("NO_CANDIDATE_PASSED", flush=True)


if __name__ == "__main__":
    main()
