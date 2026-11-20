"""E1 figures: historical checkpoints do not follow a displaced goal.

Reads the packed legacy episode rows (sprint/data/) and writes:
  figures/fig_a_success_vs_shift.{pdf,png}
  figures/fig_b_outcome_classes.{pdf,png}
  figures/fig_c_tracking_gain.{pdf,png}
  figures/figS_act_a0_outcomes.{pdf,png}   (supplementary, ACT 6-step chunks)
  reports/E1.json                          (machine-readable copy of every number)

    python3 -B sprint/lanes/evid/make_figures_e1.py

All metrics come from sprint/lib/goalmetrics.py; no other definitions are used.
Legacy data uses metres/degrees and first-hit termination; axes are labelled in mm.
"""
import gzip
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from sprint.lib import goalmetrics as gm  # noqa: E402

PACK = ROOT / "sprint/data/historical_checkpoint_episodes.jsonl.gz"
PACK_SHA256 = "e2fe0ecbe5e9ada1c18cf202bb28324e59d5b5ae7eeda3870178b6f50dde0b80"
STAGES = ("scan", "confirmation", "local_confirmation")
OUT_FIG = Path(__file__).resolve().parent / "figures"
OUT_REP = Path(__file__).resolve().parent / "reports"

# Display names; act_a2 is the same ACT weight executed with temporal ensembling,
# act_a0 the same weight executed in 6-step chunks (supplementary only).
NAME = {"act_a2": "ACT (temporal ensembling)",
        "act_a0": "ACT (6-step chunks)",
        "diffusion": "Diffusion Policy"}
COLOR = {"act_a2": "#1f77b4", "diffusion": "#2ca02c", "act_a0": "#9467bd"}
CLS_COLOR = {"follow": "#2ca02c", "both": "#c7c7c7", "stale": "#d62728",
             "other": "#f2c14e"}
MAIN = ("act_a2", "diffusion")
SHIFT_MM = (0, 10, 20, 40)


def load():
    raw = PACK.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PACK_SHA256:
        raise SystemExit("packed evidence changed")
    return [json.loads(l) for l in gzip.decompress(raw).splitlines()]


def magnitude_mm(row):
    return round(1000 * math.hypot(*row["delta"]))


def cell_stats(rows, policy, kind, mm):
    sel = [r for r in rows if r["variant"] == policy and r["kind"] == kind
           and magnitude_mm(r) == mm]
    table = gm.decompose(sel, gm.so100_legacy_flags, lambda r: True)[True]
    n = table["n"]
    out = {"n": n, "invalid": table["invalid"]}
    for c in gm.CLASSES:
        out[c] = table[c]
        out[c + "_pct"] = table[c] / n if n else float("nan")
    out["success"] = table["follow"] + table["both"]
    out["success_rate"] = out["success"] / n if n else float("nan")
    out["wilson95"] = list(gm.wilson(out["success"], n))
    return out


def fig_a(rows, report):
    kinds = (("object", "Object shift only"),
             ("target", "Goal shift only"),
             ("joint", "Object + goal shift together"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, (kind, title) in zip(axes, kinds):
        for pol in MAIN:
            xs, ys, lo, hi = [], [], [], []
            for mm in SHIFT_MM:
                cell = cell_stats(rows, pol, "home" if mm == 0 else kind, mm)
                if mm == 0:
                    cell = cell_stats(rows, pol, "home", 0)
                if not cell["n"]:
                    continue
                xs.append(mm)
                ys.append(100 * cell["success_rate"])
                lo.append(100 * (cell["success_rate"] - cell["wilson95"][0]))
                hi.append(100 * (cell["wilson95"][1] - cell["success_rate"]))
                report["fig_a"].append({"policy": pol, "kind": kind, "mm": mm,
                                        "n": cell["n"],
                                        "success_pct": round(100 * cell["success_rate"], 2),
                                        "wilson95": [round(100 * v, 2)
                                                     for v in cell["wilson95"]]})
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=4, lw=1.4,
                        capsize=3, color=COLOR[pol], label=NAME[pol])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Displacement (mm)")
        ax.set_xticks(SHIFT_MM)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Success rate (%)")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Success rate vs displacement magnitude (first-hit criterion)", y=1.02,
                 fontsize=11)
    fig.tight_layout()
    save(fig, "fig_a_success_vs_shift")


def fig_b(rows, report):
    kinds = (("target", "Goal shift only"), ("joint", "Object + goal shift together"))
    mms = (10, 20, 40)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    width = 0.38
    for ax, (kind, title) in zip(axes, kinds):
        for j, pol in enumerate(MAIN):
            bottoms = np.zeros(len(mms))
            for cname in gm.CLASSES:
                vals = []
                for i, mm in enumerate(mms):
                    cell = cell_stats(rows, pol, kind, mm)
                    vals.append(100 * cell[cname + "_pct"])
                    report["fig_b"].append(
                        {"policy": pol, "kind": kind, "mm": mm, "n": cell["n"],
                         "class": cname, "count": cell[cname],
                         "pct": round(100 * cell[cname + "_pct"], 2)})
                x = np.arange(len(mms)) + (j - 0.5) * (width + 0.04)
                hatch = "///" if cname == "both" else ""
                edge = "#555555" if cname == "both" else "white"
                ax.bar(x, vals, width, bottom=bottoms, color=CLS_COLOR[cname],
                       hatch=hatch, edgecolor=edge, linewidth=0.5,
                       label={"follow": "follow (new goal only)",
                              "both": "both (tolerance overlap)",
                              "stale": "stale (home goal only)",
                              "other": "other (neither)"}[cname]
                       if (pol == "act_a2" and kind == "target") else None)
                bottoms += vals
            for i, mm in enumerate(mms):
                cell = cell_stats(rows, pol, kind, mm)
                ax.text(i + (j - 0.5) * (width + 0.04), 102, f"{NAME[pol].split(' ')[0]}",
                        ha="center", fontsize=7, color=COLOR[pol])
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(mms)))
        ax.set_xticklabels([f"{m} mm" for m in mms])
        ax.set_ylim(0, 108)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Share of rollouts (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=4,
               frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Outcome classes under goal displacement (left bar: ACT temporal "
                 "ensembling, right bar: Diffusion)", y=1.03, fontsize=11)
    fig.tight_layout()
    save(fig, "fig_b_outcome_classes")


def fig_c(rows, report):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    rng = np.random.default_rng(20261120)
    for ax, pol in zip(axes, MAIN):
        home = [r for r in rows if r["variant"] == pol and r["kind"] == "home"
                and r["valid"]]
        base = (statistics.mean(r["final_dx"] for r in home),
                statistics.mean(r["final_dy"] for r in home))
        xs, ys = [], []
        for r in rows:
            if r["variant"] != pol or r["kind"] != "target" or not r["valid"]:
                continue
            _, _, g, e = gm.so100_legacy_flags(r)
            gm_mag = math.hypot(*g)
            if gm_mag == 0:
                continue
            ux, uy = g[0] / gm_mag, g[1] / gm_mag
            xs.append(1000 * gm_mag)
            ys.append(1000 * ((e[0] - base[0]) * ux + (e[1] - base[1]) * uy))
        xs = np.array(xs)
        ys = np.array(ys)
        gain = gm.tracking_gain(
            [((x / 1000, 0.0), (y / 1000, 0.0)) for x, y in zip(xs, ys)])
        jit = rng.uniform(-1.2, 1.2, size=len(xs))
        ax.scatter(xs + jit, ys, s=7, alpha=0.25, color=COLOR[pol], linewidths=0)
        xx = np.array([0.0, 55.0])
        ax.plot(xx, 0.0 * xx, "k--", lw=1, label="slope 0 (ignores goal)")
        ax.plot(xx, 1.0 * xx, "k:", lw=1, label="slope 1 (full tracking)")
        ax.plot(xx, gain * xx, color=COLOR[pol], lw=2,
                label=f"fit, gain = {gain:+.2f}")
        ax.set_title(NAME[pol], fontsize=10)
        ax.set_xlabel("Goal displacement (mm)")
        ax.set_xlim(-4, 58)
        ax.set_ylim(-15, 60)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
        report["fig_c"].append({"policy": pol, "n": int(len(xs)),
                                "baseline_mm": [round(1000 * b, 2) for b in base],
                                "pooled_tracking_gain": round(gain, 3)})
    axes[0].set_ylabel("Endpoint displacement along goal axis (mm)")
    fig.suptitle("Goal-only shift: endpoint vs goal displacement (all magnitudes "
                 "pooled per policy)", y=1.02, fontsize=11)
    fig.tight_layout()
    save(fig, "fig_c_tracking_gain")


def fig_s(rows, report):
    pol = "act_a0"
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    groups = [("home", 0), ("joint", 20), ("target", 20)]
    bottoms = np.zeros(len(groups))
    for cname in gm.CLASSES:
        vals = []
        for i, (kind, mm) in enumerate(groups):
            cell = cell_stats(rows, pol, kind, mm)
            vals.append(100 * cell[cname + "_pct"])
            report["fig_s"].append({"policy": pol, "kind": kind, "mm": mm,
                                    "n": cell["n"], "class": cname,
                                    "count": cell[cname],
                                    "pct": round(100 * cell[cname + "_pct"], 2)})
        hatch = "///" if cname == "both" else ""
        edge = "#555555" if cname == "both" else "white"
        ax.bar(range(len(groups)), vals, 0.55, bottom=bottoms,
               color=CLS_COLOR[cname], hatch=hatch, edgecolor=edge,
               linewidth=0.5,
               label={"follow": "follow", "both": "both (overlap)",
                      "stale": "stale", "other": "other"}[cname])
        bottoms += vals
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(["home\nn=100", "joint 20 mm\nn=100", "goal 20 mm\nn=100"],
                       fontsize=8)
    ax.set_ylabel("Share of rollouts (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("ACT (6-step chunks) — supplementary", fontsize=10)
    fig.tight_layout()
    save(fig, "figS_act_a0_outcomes")


def save(fig, name):
    OUT_FIG.mkdir(exist_ok=True)
    fig.savefig(OUT_FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_FIG / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def main():
    rows = [r for r in load() if r["stage"] in STAGES]
    report = {"pack_sha256": PACK_SHA256, "stages": list(STAGES),
              "criterion": "legacy first-hit; hit_home from terminal pose",
              "cost": {"colab_units_used": 0, "gpu_hours": 0, "wall_hours": 0.01},
              "deviations": [
                  "fig_c slope pools all target magnitudes 10-52 mm; the precheck reports per-magnitude values",
                  "52 mm group included in fig_c scatter (n=20/policy) but not in fig_a/fig_b (brief axis is 0/10/20/40)",
                  "one valid=false target episode per policy excluded as in the precheck, giving n=559 in fig_c",
              ],
              "fig_a": [], "fig_b": [], "fig_c": [], "fig_s": []}
    fig_a(rows, report)
    fig_b(rows, report)
    fig_c(rows, report)
    fig_s(rows, report)
    OUT_REP.mkdir(exist_ok=True)
    (OUT_REP / "E1.json").write_text(json.dumps(report, indent=1) + "\n")
    print("wrote reports/E1.json")


if __name__ == "__main__":
    main()
