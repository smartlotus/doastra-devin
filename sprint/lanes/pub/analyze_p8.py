#!/usr/bin/env python3
"""P8 analysis: amplitude sweep — follow rate + tracking gain vs displacement amplitude."""
import gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sprint.lib.goalmetrics import standard_summary, tracking_gain

ROWS = Path(__file__).parent / "rows"
rows = []
for f in sorted(ROWS.glob("P8.diffusion_pusht.*.jsonl.gz")):
    with gzip.open(f) as fh:
        for line in fh:
            rows.append(json.loads(line))
print(f"loaded {len(rows)} rows")

summary = standard_summary(rows)
out = Path(__file__).parent / "reports"
(out / "P8.summary.json").write_text(json.dumps(summary, indent=1))

# per-arm per-seed per-amp table: success rates + follow rates per criterion
cells = summary["cells"]
table = {}
for c in cells:
    if c["kind"] not in ("home", "goal"):
        continue
    key = (c["arm"], c["train_seed"], c["kind"], c["shift"] if c["kind"] == "goal" else 0)
    table[key] = c
gains = {(g["arm"], g["train_seed"], g["shift"]): g["tracking_gain"] for g in summary["gains"] if g["kind"] == "goal"}

amps = [12, 24, 48]
lines = []
for arm in ("CTRL", "EQ14"):
    for seed in (0, 1, 2):
        home = table.get((arm, seed, "home", 0), {})
        row_d = {"arm": arm, "seed": seed,
                 "home_first": home.get("success_first", 0) / max(home.get("n", 1), 1),
                 "home_hold10": home.get("success_hold10", 0) / max(home.get("n", 1), 1)}
        for a in amps:
            c = table.get((arm, seed, "goal", a), {})
            n = c.get("n", 1) or 1
            row_d[f"first@{a}"] = c.get("success_first", 0) / n
            row_d[f"follow_first@{a}"] = (c.get("follow_first", 0) + c.get("both_first", 0)) / n
            row_d[f"hold10@{a}"] = c.get("success_hold10", 0) / n
            row_d[f"gain@{a}"] = gains.get((arm, seed, a))
        lines.append(row_d)

analysis = {"per_seed": lines}
(out / "P8.analysis.json").write_text(json.dumps(analysis, indent=1))

for d in lines:
    print(d["arm"], d["seed"], "home", round(d["home_first"], 2),
          " | ".join(f"{a}px f{d[f'first@{a}']:.2f} g{(d[f'gain@{a}'] or 0):.2f}" for a in amps))

# figure: follow rate (first) + gain vs amplitude, CTRL vs EQ14 pooled over seeds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for arm, color in (("CTRL", "gray"), ("EQ14", "tab:red")):
    sel = [d for d in lines if d["arm"] == arm]
    xs = amps
    follow = [[d[f"follow_first@{a}"] for d in sel] for a in amps]
    gain = [[d[f"gain@{a}"] or 0 for d in sel] for a in amps]
    fmean = [sum(v) / len(v) for v in follow]
    gmean = [sum(v) / len(v) for v in gain]
    axes[0].plot(xs, fmean, "-o", color=color, label=arm)
    axes[1].plot(xs, gmean, "-o", color=color, label=arm)
    for i, a in enumerate(amps):
        axes[0].scatter([a] * 3, follow[i], color=color, alpha=0.4, s=12)
        axes[1].scatter([a] * 3, gain[i], color=color, alpha=0.4, s=12)
axes[0].set_xlabel("goal displacement (env px)"); axes[0].set_ylabel("reach-displaced-goal rate (first)")
axes[1].set_xlabel("goal displacement (env px)"); axes[1].set_ylabel("tracking gain")
for ax in axes:
    ax.legend(); ax.set_xticks(amps)
fig.suptitle("P8 amplitude sweep: EQ14 vs CTRL (goal-only displacement, 100 seeds/cell)")
fig.tight_layout()
fig.savefig(out / "P8_amplitude_sweep.png", dpi=140)
print("figure saved")
