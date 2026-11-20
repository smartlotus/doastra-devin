# AUDIT_SWEEP — offline claims sweep for the papers group (lane `act`)

Lane: `act` · Branch: `codex/devin-act` · Session: `devin-4e5e14f5aefe41fe92528a8b0de2a861`

Sweeps the quantitative claims of `papers/20261105_strong_model_comparison`
and `papers/20261031_encoder_reuse_submission` NOT covered by the earlier
packages: `provenance.tex` digest cells, every `table_*.tex` of the
encoder-reuse manuscript, and `reproduced_*` consistency against the vendored
1300-row outcomes archive and 1184-row diffusion archive.

```
python3 -B devin/work/act/audit_sweep_claims.py   # writes audit_sweep_claims.json
```

## Result

**225 checks · 1 finding · 8 NOT_RECOMPUTABLE flags.**

The single failing check is a genuine provenance drift:
`numerical/README.md` sha256 prefix is `609607d7142eb837` but
`numerical/MANIFEST.json` records `fa4ec6603f3be7b6` — the README was edited
after the manifest was generated on the original machine. Cosmetic only: the
README is documentation; every data/code file digest in the manifest matches.
Report to R0/operator if the manifest should be refreshed.

## Reproduced

### provenance.tex (23 rows)
- All 14 single-file digest cells (sha256 first-16) recomputed — including
  OUTPUT_CONTRACT.json, training-pool manifest, RAW48, ACT_RESULTS/SUMMARY/
  REPORT, 043–054 cloud audit + binding, SCIENCE029, ACCEPTANCE054,
  smol ANALYSIS, pi0 CSV + LOCAL_RECOMPUTATION, BEHAVIOR_COMPARISON.
- Both vendored series digests: `ACT trace rehashes` (33 SCIENCE030–062
  files) and `ACT native batch receipts` (33 ACCEPTANCE030–062 files) —
  sha256 over sorted (label, full-digest) pairs.

### encoder_reuse tables (all cells)
- `table_results.tex` — 8 rows: k/n vs the 1300-row `outcomes.csv`, Wilson
  bounds recomputed, parameter counts (11.34/11.77/266.55 M) vs
  `cost_samples.json`, p50/p95 latency vs raw `warm_ms` arrays (numpy linear
  percentile replicated in stdlib).
- `table_act_results.tex` — 34/100, 33/100 + Wilson; 51.55 M =
  `deployed_parameters` 51,549,058 from `ACT_SERVING_COSTS.json`.
- `table_paired` / `table_robot_paired` / `table_sampler_paired` — all 15
  contrasts' wins/losses and pp differences recomputed by pairing
  `outcomes.csv` on shared reset ids; exact two-sided McNemar recomputed;
  Holm adjustment recomputed inside each family (4/4/2/3 tests); recorded
  bootstrap intervals checked as stored values (draws flagged).
- `table_act_paired` — all 6 ACT-minus-retained contrasts recomputed by
  pairing `ACT_OUTCOMES.csv` against `outcomes.csv` (same 100 reset ids);
  McNemar + separate six-test Holm family reproduced; all table cells exact.
- `table_act_failures` — 66/100 and 67/100 failures; position-only split
  (final_dxy ≤ 15 mm) 10/9 → other failures 56/58.
- `table_act_costs` — all 4 seed/repeat profiles: construction_ms,
  first_query_ms, query p50/p95, peak allocated/reserved MiB vs
  `ACT_SERVING_COSTS.json`; 2 distinct sealed checkpoint sha256.
- `table_sampler_result` — DDIM25 74/100, R3M 3/100 and 5/100 + Wilson +
  params + latency.
- `table_encoder_control` — FTE vs untrained 4/100 and 10/100, +46/+31 pp,
  bootstrap CIs, Holm 6.96e-13 / 1.23e-07.

### reproduced_* consistency
- `reproduced_statistics.json` summary for all 13 models vs `outcomes.csv`.
- `reproduced_development.json` — all 12 arm×phase counts recomputed from
  the two pilot files' `reading.pairs` (recovery n=4, retention n=2 each).
- `diffusion_summary.json` — 1184 rows = 2 update levels × 4 seeds × 148;
  per-level valid/success/category counts; all 4 paired seed contrasts
  (gain/loss/exact McNemar); mean_difference_pp 10.135 and
  seed_difference_sd_pp 4.238 recomputed; comparable flags (15 original
  batches).
- `MANIFEST.json` — 13 models / 1300 outcomes / 15 contrasts / 11 cost
  records; all vendored file digests match (README drift noted above);
  unvendored manifest entries exactly the two npz payloads.

## NOT_RECOMPUTABLE in this clone

1. ACT historical-counter rows (48) + their series digest — counter sources
   are `C:\Users\...COMMIT.json` Windows paths.
2. `SmolVLA` provenance rows (6): PROMOTION_250, BUDGET, VALIDATION_0/250,
   evaluation directories — Windows run root.
3. `table_loading.tex` timings — loading profiles for retained models not
   vendored (cost_samples has warm_ms only).
4. Bootstrap interval redraws (paired 10000-draw rng7301, diffusion batch) —
   numpy; recorded values checked instead.
5. `correction_mae_mm` — `correction_predictions.npz` unvendored.
6. development_fresh / shared_cut internals — row semantics beyond file
   presence/counts.
7. Diffusion training-curve reduction — `diffusion_training_curve.csv`
   aggregation is numpy work; summary cells verified via behavior CSV.
8. Manuscript prose not bound to tables — spot coverage only via cells.
