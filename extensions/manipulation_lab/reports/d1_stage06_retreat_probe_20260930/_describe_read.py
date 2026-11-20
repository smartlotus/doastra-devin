"""Descriptive read of the probe report, without touching the registered branch decision.

The chartered table returned one label; this asks what the 1850 cells actually say: how agreement
depends on how late after the demonstrated release the anchor sits, whether the two weak policies fail
everywhere or only on the foreign recording run, and whether the control proves the model is not just
predicting "up" whenever it sees a near-goal frame.
"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[2]
report = json.loads((LAB / "reports/d1_stage06_retreat_probe_20260930/PROBE_REPORT.json")
                    .read_text(encoding="utf-8"))
rows = report["cells_record"]
print("registered branch:", report["branch"], "-", report["branch_rationale"]["reason"])
print("cells:", len(rows), "| elapsed:", report["elapsed_seconds"], "s of", report["budget_seconds"], "s cap")
speed = [row["seconds_per_cell"] for row in rows]
print(f"in-pass seconds per cell: median {np.median(speed):.5f}  p90 {float(np.percentile(speed, 90)):.5f}"
      f"  max {max(speed):.5f}")

by = defaultdict(list)
for row in rows:
    by[(row["policy"], row["set"], row["kind"])].append(row)
policies = sorted({row["policy"] for row in rows})


def rate(items, predicate):
    return float(np.mean([bool(predicate(item)) for item in items])) if items else None


def text(value, digits=3):
    return "  -  " if value is None else f"{value:.{digits}f}"


print("\n## held-out retreat agreement split by recording source")
print(f"{'policy':20s} {'cohortA n':9s} {'cohortA':8s} {'m1 val/test n':13s} {'m1 val/test':12s} all")
for policy in policies:
    cohort = [r for r in by[(policy, "held_out", "retreat")]
              if r["episode"].startswith("cube_place_cohort_a")]
    bundle = [r for r in by[(policy, "held_out", "retreat")] if not r["episode"].startswith("cube_place")]
    all_rows = cohort + bundle
    print(f"{policy:20s} {len(cohort):9d} {text(rate(cohort, lambda r: r['predicted_dz_mean'] > 0)):8s} "
          f"{len(bundle):13d} {text(rate(bundle, lambda r: r['predicted_dz_mean'] > 0)):12s} "
          f"{text(rate(all_rows, lambda r: r['predicted_dz_mean'] > 0))}")

print("\n## agreement vs how late after the demonstrated release the anchor sits (held-out)")
buckets = [(1, 4), (5, 8), (9, 12), (13, 18), (19, 40)]
header = " ".join(f"{lo}-{hi:<3d}" for lo, hi in buckets)
print(f"{'policy':20s} {header}")
for policy in policies:
    cells = []
    for lo, hi in buckets:
        subset = [r for r in by[(policy, "held_out", "retreat")]
                  if r["release_row"] is not None and lo <= r["start"] - r["release_row"] <= hi]
        value = rate(subset, lambda r: r["predicted_dz_mean"] > 0)
        cells.append(f"{text(value, 2)}({len(subset):2d})")
    print(f"{policy:20s} {' '.join(cells)}")

print("\n## control: does the model merely say 'up' near the goal?")
print("anchors whose demonstrated action descends; share predicting descent")
for policy in policies:
    subset = by[(policy, "held_out", "control")] + by[(policy, "contrast", "control")]
    if not subset:
        print(f"  {policy:20s} no control cells")
        continue
    predicted = [r["predicted_dz_mean"] for r in subset]
    print(f"  {policy:20s} n={len(subset):3d} descent-predicted "
          f"{rate(subset, lambda r: r['predicted_dz_mean'] < 0):.3f} "
          f"median predicted dz {float(np.median(predicted)):+.4f}")

print("\n## trained-frame vs held-out frame")
for policy in policies:
    trained = rate(by[(policy, "contrast", "retreat")], lambda r: r["predicted_dz_mean"] > 0)
    held = rate(by[(policy, "held_out", "retreat")], lambda r: r["predicted_dz_mean"] > 0)
    print(f"  {policy:20s} trained {text(trained)} (n={len(by[(policy, 'contrast', 'retreat')])})  "
          f"held-out {text(held)} (n={len(by[(policy, 'held_out', 'retreat')])})  "
          f"delta {trained - held:+.3f}")

print("\n## magnitude, not just sign")
print(f"{'policy':20s} {'set':9s} median predicted dz  median demonstrated dz  median dz_l1")
for policy in policies:
    for which in ("held_out", "contrast"):
        subset = by[(policy, which, "retreat")]
        if not subset:
            continue
        print(f"  {policy:20s} {which:9s} "
              f"{float(np.median([r['predicted_dz_mean'] for r in subset])):+.4f}          "
              f"{float(np.median([r['demonstrated_dz_mean'] for r in subset])):+.4f}"
              f"                 {float(np.median([r['dz_l1'] for r in subset])):.4f}")
