#!/usr/bin/env python3
"""Compute whether the 0.95-coverage success regions of the undisplaced and
displaced goals can overlap on the public PushT benchmark, per displacement
magnitude, using the env's own shapely geometry (same oracle as P6).

For each magnitude d (px) we search pose offsets (dx, dy, yaw) and take
max min(coverage vs home goal, coverage vs displaced goal). The regions can
overlap iff the max reaches 0.95. Writes pub_overlap.json next to this file.

Requires gym-pusht==0.1.8 + shapely (CPU only). The search is a coarse grid +
midpoint refinement; the symmetry of the task means the optimum sits near the
midpoint pose, which the refinement covers densely.
"""
import json
import sys
from pathlib import Path

import numpy as np
import gymnasium as gym
from shapely import affinity

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pub"))
import displacement as D  # noqa: E402

OUT = Path(__file__).resolve().parent / "pub_overlap.json"


def main():
    env = gym.make("gym_pusht/PushT-v0", render_mode="rgb_array")
    env.reset(seed=0)
    o = D.CoverageOracle(env)
    G = o._goal_local
    area = o._goal_area

    def cov(dx, dy, th):
        g2 = affinity.translate(
            affinity.rotate(G, th, origin=(0, 0), use_radians=True), dx, dy)
        return G.intersection(g2).area / area

    # tolerance profile of a single success region (for the writeup)
    tol = {"pos_px_at_threshold": None, "yaw_rad_at_threshold": None}
    for dx in np.linspace(0.5, 6.0, 56):
        if cov(dx, 0.0, 0.0) < 0.95:
            tol["pos_px_at_threshold"] = round(float(dx), 2)
            break
    for th in np.linspace(0.005, 0.2, 80):
        if cov(0.0, 0.0, th) < 0.95:
            tol["yaw_rad_at_threshold"] = round(float(th), 3)
            break

    res = {"method": ("max over (dx,dy,yaw) grid of min(coverage vs home goal, "
                      "coverage vs displaced goal); overlap possible iff >=0.95"),
           "threshold": 0.95, "tolerance_profile": tol, "amplitudes": {}}
    for d in (12.0, 24.0, 48.0, 72.0):
        best, bp = 0.0, None
        # coarse: offsets along the joining axis dominate; allow some yaw
        for dx in np.linspace(0, d, 25):
            for dy in np.linspace(-15, 15, 31):
                for th in np.linspace(-0.35, 0.35, 29):
                    if cov(dx, dy, th) < 0.5:
                        continue
                    m = min(cov(dx, dy, th), cov(dx - d, dy, th))
                    if m > best:
                        best, bp = m, (dx, dy, th)
        # refine around the best point
        if bp:
            bx, by, bt = bp
            for dx in np.linspace(bx - 3, bx + 3, 61):
                for dy in np.linspace(by - 4, by + 4, 33):
                    for th in np.linspace(bt - 0.2, bt + 0.2, 33):
                        m = min(cov(dx, dy, th), cov(dx - d, dy, th))
                        if m > best:
                            best, bp = m, (dx, dy, th)
        res["amplitudes"][int(d)] = {
            "max_min_coverage": round(best, 4),
            "argmax": [round(float(v), 2) for v in bp] if bp else None,
            "overlap_possible": bool(best >= 0.95)}
        print(d, res["amplitudes"][int(d)], flush=True)

    OUT.write_text(json.dumps(res, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
