#!/usr/bin/env python3
"""P9 analysis: subpixel hypothesis — success_first at 16/32/64px (P9) vs 12/24px (P8) per seed."""
import gzip, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sprint.lib.goalmetrics import standard_summary

ROWS = Path(__file__).parent / "rows"

def load(prefix):
    rows = []
    for f in sorted(ROWS.glob(f"{prefix}.diffusion_pusht.*.jsonl.gz")):
        with gzip.open(f) as fh:
            for line in fh:
                rows.append(json.loads(line))
    return rows

p9 = load("P9")
p8 = load("P8")
print(f"loaded P9={len(p9)} rows, P8={len(p8)} rows")

summary9 = standard_summary(p9)
out = Path(__file__).parent / "reports"
(out / "P9.summary.json").write_text(json.dumps(summary9, indent=1))

# merge both summaries for per-cell lookup
cells = {}
for summ in (standard_summary(p8), summary9):
    for c in summ["cells"]:
        if c["kind"] in ("home", "goal"):
            cells[(c["arm"], c["train_seed"], c["kind"], c["shift"] if c["kind"] == "goal" else 0)] = c

def rate(c):
    if not c:
        return None
    return c.get("success_first", 0) / max(c.get("n", 1), 1)

lines = []
verdicts = []
for arm in ("CTRL", "EQ14"):
    for seed in (0, 1, 2):
        home = rate(cells.get((arm, seed, "home", 0)))
        lo = [rate(cells.get((arm, seed, "goal", a))) for a in (12, 24)]
        hi = [rate(cells.get((arm, seed, "goal", a))) for a in (16, 32, 64)]
        if any(v is None for v in lo + hi):
            raise SystemExit(f"incomplete cells for {arm} seed {seed}: "
                             f"lo={lo} hi={hi} — refusing verdict on partial data")
        lo_mean = sum(lo) / len(lo)
        hi_mean = sum(hi) / len(hi)
        d = {"arm": arm, "seed": seed, "home_first": home,
             "mean_12_24": lo_mean, "mean_16_32_64": hi_mean,
             "delta": hi_mean - lo_mean,
             "by_amp": {str(a): rate(cells.get((arm, seed, "goal", a))) for a in (12, 16, 24, 32, 48, 64)}}
        lines.append(d)
        verdicts.append((arm, seed, d["delta"]))
        print(arm, seed, "home", round(home or 0, 2), "lo", round(lo_mean, 3), "hi", round(hi_mean, 3), "delta", round(d["delta"], 3))

# registered prediction: EQ14 each seed hi_mean >= lo_mean + 0.08
eq = [v for v in verdicts if v[0] == "EQ14"]
holds = all(d >= 0.08 for _, _, d in eq)
analysis = {"per_seed": lines,
            "prediction": {
                "registered": "EQ14 per-seed mean success_first at 16/32/64px >= 12/24px mean + 8pp (each seed)",
                "per_seed_delta": {f"EQ14_s{s}": round(d, 4) for a, s, d in eq},
                "holds": holds}}
(out / "P9.analysis.json").write_text(json.dumps(analysis, indent=1))
print("PREDICTION HOLDS" if holds else "PREDICTION FAILS", json.dumps(analysis["prediction"]["per_seed_delta"]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 4.5))
amps_all = [12, 16, 24, 32, 48, 64]
for arm, color in (("CTRL", "gray"), ("EQ14", "tab:red")):
    sel = [d for d in lines if d["arm"] == arm]
    xs, ym = [], []
    for a in amps_all:
        vals = [d["by_amp"][str(a)] for d in sel if d["by_amp"][str(a)] is not None]
        if vals:
            xs.append(a); ym.append(sum(vals) / len(vals))
            ax.scatter([a] * len(vals), vals, color=color, alpha=0.4, s=12)
    ax.plot(xs, ym, "-o", color=color, label=arm)
ax.axvspan(12, 24, color="blue", alpha=0.06)
ax.set_xlabel("goal displacement (env px)")
ax.set_ylabel("success_first rate")
ax.set_title("P9 subpixel test: success_first vs amplitude (P8 12/24/48 + P9 16/32/64)")
ax.legend()
fig.tight_layout()
fig.savefig(out / "P9_subpixel_test.png", dpi=140)
print("figure saved")
