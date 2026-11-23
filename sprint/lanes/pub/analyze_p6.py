#!/usr/bin/env python3
"""P6 (CPU-only): answer three questions from existing P3/P5 episode records.

(a) After a goal displacement, where does the block end up (distances to the
    displaced goal vs the home goal) per arm?
(b) Is stale=0 on the public baseline real, or is hit_home miscomputed?
    Manual audit of 20 episodes against a freshly built CoverageOracle.
(c) EQ episodes: after the first hit on the displaced goal, why can't the
    block stay there? (overshoot along the shift direction vs fall-back)

Usage: python3 analyze_p6.py --write
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
LANE = Path(__file__).resolve().parent
ROWS = LANE / "rows"
HOME_GOAL = np.array([256.0, 256.0, np.pi / 4])
THR = 0.95
SEEDS = {0, 1, 2}


def load(pattern):
    rows = []
    for fn in sorted(ROWS.glob(pattern)):
        for line in gzip.open(fn):
            rows.append(json.loads(line))
    return rows


def displaced(rows):
    return [r for r in rows if r["kind"] in ("goal", "joint")]


def dists(rows, oracle):
    """Per episode: dist(block_end -> goal_cur), dist(block_end -> home),
    recomputed coverages at the end pose, signed overshoot along g."""
    out = []
    for r in rows:
        end = np.asarray(r["block_pose_end"][:2])
        goal = np.asarray(r["goal_pose"][:2])
        g = np.asarray(r["g"])
        d_goal = float(np.linalg.norm(end - goal))
        d_home = float(np.linalg.norm(end - HOME_GOAL[:2]))
        bp = r["block_pose_end"]
        cov_g = float(oracle.coverage(bp, r["goal_pose"]))
        cov_h = float(oracle.coverage(bp, HOME_GOAL))
        s = None
        gn = np.linalg.norm(g)
        if gn > 0:
            s = float(np.dot(end - goal, g / gn))
        yaw_err = float(abs((bp[2] - r["goal_pose"][2] + np.pi) % (2 * np.pi) - np.pi))
        out.append({"seed": r["reset_seed"], "kind": r["kind"],
                    "d_goal": d_goal, "d_home": d_home,
                    "cov_goal_end": cov_g, "cov_home_end": cov_h,
                    "overshoot": s, "yaw_err": yaw_err,
                    "hit_cur_first": r["hit_current_first"],
                    "hit_cur_hold10": r["hit_current_hold10"],
                    "hit_cur_final": r["hit_current_final"],
                    "hit_home_first": r["hit_home_first"],
                    "hit_home_final": r["hit_home_final"],
                    "t_first_cur": r["t_first_current"],
                    "valid": r["valid"]})
    return out


def q(v, ps=(25, 50, 75)):
    v = np.asarray([x for x in v if x is not None])
    return {f"p{p}": round(float(np.percentile(v, p)), 2) for p in ps}


def part_a(groups, name):
    res = {}
    for arm, ds in groups.items():
        ds = [d for d in ds if d["valid"]]
        res[arm] = {
            "n": len(ds),
            "d_end_to_displaced_goal": q([d["d_goal"] for d in ds]),
            "d_end_to_home_goal": q([d["d_home"] for d in ds]),
            "frac_cov_goal_end": round(np.mean([d["cov_goal_end"] >= THR for d in ds]), 4),
            "frac_cov_home_end": round(np.mean([d["cov_home_end"] >= THR for d in ds]), 4),
            "frac_follow_final": round(np.mean([d["hit_cur_final"] for d in ds]), 4),
            "frac_stale_final": round(np.mean([d["hit_home_final"] for d in ds]), 4),
        }
    return res


def part_b(oracle):
    """Verify hit_home computation on P3 public baseline displaced cells."""
    base = displaced(load("P3.diffusion_pusht.PUBLIC.c0[1-8].*.gz"))
    n_hit_home_first = sum(r["hit_home_first"] for r in base)
    n_hit_home_final = sum(r["hit_home_final"] for r in base)
    # internal consistency: final-hit implies first-hit
    logic_err = sum(1 for r in base if r["hit_home_final"] and not r["hit_home_first"])
    # recompute end-pose coverage for every row
    mismatches = []
    audit_pool = []
    for r in base:
        cov_h = oracle.coverage(r["block_pose_end"], HOME_GOAL)
        if (cov_h > THR) != bool(r["hit_home_final"]):
            mismatches.append(r["reset_seed"])
        audit_pool.append((r, cov_h))
    # deterministic stratified 20-episode manual audit:
    # first 5 goal + first 5 joint per direction class -> pick evenly spread
    goals = [x for x in audit_pool if x[0]["kind"] == "goal"]
    joints = [x for x in audit_pool if x[0]["kind"] == "joint"]
    audit = goals[:: max(1, len(goals) // 10)][:10] + \
        joints[:: max(1, len(joints) // 10)][:10]
    # plus the 5 episodes ending closest to the home goal — the only
    # candidates where hit_home could conceivably have fired
    audit += sorted(audit_pool, key=lambda x: float(
        np.linalg.norm(np.asarray(x[0]["block_pose_end"][:2]) - HOME_GOAL[:2])))[:5]
    audit_rows = []
    for r, cov_h in audit:
        end = r["block_pose_end"]
        audit_rows.append({
            "reset_seed": r["reset_seed"], "kind": r["kind"],
            "g": r["g"],
            "dist_end_to_home": round(float(np.linalg.norm(
                np.asarray(end[:2]) - HOME_GOAL[:2])), 2),
            "yaw_err_rad": round(float(abs(
                (end[2] - HOME_GOAL[2] + np.pi) % (2 * np.pi) - np.pi)), 3),
            "coverage_end_home_recomputed": round(cov_h, 4),
            "hit_home_first_stored": r["hit_home_first"],
            "hit_home_final_stored": r["hit_home_final"],
        })
    return {
        "n_displaced_baseline": len(base),
        "hit_home_first_count": n_hit_home_first,
        "hit_home_final_count": n_hit_home_final,
        "final_implies_first_violations": logic_err,
        "end_coverage_recompute_mismatches": len(mismatches),
        "mismatch_seeds": mismatches[:20],
        "min_dist_end_to_home": round(min(
            float(np.linalg.norm(np.asarray(r["block_pose_end"][:2]) - HOME_GOAL[:2]))
            for r in base), 2),
        "audit_20": audit_rows,
    }


def part_c(groups):
    res = {}
    for arm in ("CTRL", "INV", "EQ", "CTRL_S500", "INV_S500", "EQ_S500"):
        ds = [d for d in groups.get(arm, []) if d["valid"] and d["hit_cur_first"]]
        if not ds:
            res[arm] = {"n_first_hit": 0}
            continue
        overshoot = [d["overshoot"] for d in ds if d["overshoot"] is not None]
        res[arm] = {
            "n_first_hit": len(ds),
            "p_hold10": round(np.mean([d["hit_cur_hold10"] for d in ds]), 4),
            "p_final": round(np.mean([d["hit_cur_final"] for d in ds]), 4),
            "t_first_median": float(np.median([d["t_first_cur"] for d in ds])),
            "steps_after_first_median": float(
                np.median([300 - d["t_first_cur"] for d in ds])),
            "cov_final_median": round(float(np.median(
                [d["cov_goal_end"] for d in ds])), 4),
            "overshoot_px": q(overshoot, (10, 25, 50, 75, 90)),
            "frac_overshoot_positive": round(
                np.mean([s > 0 for s in overshoot]), 4) if overshoot else None,
            "yaw_err_median": round(float(np.median(
                [d["yaw_err"] for d in ds])), 4),
        }
    return res


def make_figures(per_arm_ds, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir.mkdir(exist_ok=True)
    arms = ["PUBLIC(P3)", "CTRL", "INV", "EQ", "CTRL_S500", "INV_S500", "EQ_S500"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm in arms:
        ds = [d for d in per_arm_ds.get(arm, []) if d["valid"]]
        if not ds:
            continue
        dg = np.sort([d["d_goal"] for d in ds])
        ax.plot(dg, np.linspace(0, 1, len(dg)), label=arm, lw=1.4)
    ax.set_xlabel("dist(block_end -> displaced goal) [sim px]")
    ax.set_ylabel("CDF")
    ax.set_xlim(0, 250); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "P6_a_dgoal_cdf.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm in arms:
        ds = [d for d in per_arm_ds.get(arm, []) if d["valid"]]
        if not ds:
            continue
        dh = np.sort([d["d_home"] for d in ds])
        ax.plot(dh, np.linspace(0, 1, len(dh)), label=arm, lw=1.4)
    ax.set_xlabel("dist(block_end -> home goal) [sim px]")
    ax.set_ylabel("CDF")
    ax.set_xlim(0, 250); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir / "P6_a_dhome_cdf.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    eq = [d for d in per_arm_ds.get("EQ", []) if d["valid"] and d["hit_cur_first"]]
    axes[0].hist([d["cov_goal_end"] for d in eq], bins=30, color="C2")
    axes[0].set_xlabel("final coverage vs displaced goal")
    axes[0].set_title(f"EQ first-hit episodes (n={len(eq)})")
    os_ = [d["overshoot"] for d in eq if d["overshoot"] is not None]
    axes[1].hist(os_, bins=40, color="C2")
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_xlabel("signed overshoot along g [sim px]  (>0 = pushed past goal)")
    axes[1].set_title("EQ block end relative to displaced goal")
    fig.tight_layout(); fig.savefig(out_dir / "P6_c_eq_hold.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    import gymnasium as gym
    import displacement as D
    env = gym.make("gym_pusht/PushT-v0", render_mode="rgb_array")
    env.reset(seed=0)
    oracle = D.CoverageOracle(env)

    p3_base = load("P3.diffusion_pusht.PUBLIC.c0[1-8].*.gz")
    groups = {"PUBLIC(P3)": displaced(p3_base)}
    for arm in ("CTRL", "INV", "EQ", "CTRL_S500", "INV_S500", "EQ_S500"):
        rows = []
        for s in SEEDS:
            rows += load(f"P5.diffusion_pusht.{arm}.s{s}.c0[1-8].*.gz")
        groups[arm] = displaced(rows)

    per_arm_ds = {}
    for arm, rows in groups.items():
        if rows:
            per_arm_ds[arm] = dists(rows, oracle)
            print(f"{arm}: {len(rows)} displaced episodes", flush=True)

    pa = part_a(per_arm_ds, "a")
    pb = part_b(oracle)
    pc = part_c(per_arm_ds)

    out = {"package": "P6", "part_a": pa, "part_b": pb, "part_c": pc}
    if a.write:
        (LANE / "reports" / "P6.analysis.json").write_text(
            json.dumps(out, indent=1, ensure_ascii=False))
        make_figures(per_arm_ds, LANE / "reports")
        print("wrote reports/P6.analysis.json + figures")
    else:
        print(json.dumps(out, indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
