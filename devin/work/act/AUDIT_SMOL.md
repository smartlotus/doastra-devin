# AUDIT_SMOL — offline reproduction of the SmolVLA/pi0 comparison line

Lane: `act` · Branch: `codex/devin-act` · Session: `devin-4e5e14f5aefe41fe92528a8b0de2a861`

Reproduces every quantitative claim of `papers/20261105_strong_model_comparison`
(`derived.json`, `identity_table.py` output, `tables/*.tex`) that the portable
clone vendors. No experiment, provider call, or trace replay.

## Result

**102/102 checks PASS** · 6 items recorded NOT_RECOMPUTABLE (clone lacks inputs).

Reproduce:

```
python3 -B devin/work/act/audit_smol_claims.py   # writes audit_smol_claims.json, exit 0 = PASS
```

## What was reproduced

### ACT block (`derived.json["act"]`, `ACT_SUMMARY.json`, `ACT_RESULTS.csv`)
- 384 registered rows; 382 accepted; 151 SUCCESS / 231 FAILURE; the two
  original `UNKNOWN_OPEN_NO_REPLAY` ids; 0 KNOWN_UNEXECUTED.
- Home 190/76, shift 192/75; per-checkpoint 26/94, 30/96, 48/96, 47/96.
- Shift dose split 26/96 (dose-24) + 49/96 (dose-96) — the `ActShiftLow*` /
  `ActShiftHigh*` macros.
- Exact costs 249,940 controls / 12,497,000 physics / 41,799 queries;
  native spend since rev-029 = 217,772 / 10,888,600 / 36,420 via the
  `native_revision` column; released_units = controls total;
  queries-per-full-episode = 668 // 4 = 167 (ACCEPTANCE030).
- Legacy-48 denominator 19/48 (RAW48_ANALYSIS); qualification queries 188;
  the 7 missing historical trajectory ids.

### act_trace (near-miss stratum)
- 375 traces rebuilt from RAW48 `trajectory_available` episodes + the
  vendored SCIENCE029–SCIENCE062 `new_results` (`min_dxy_mm/1000`,
  `position_ever`); 234 position reaches; 83 reaches without success.
- Per-checkpoint near_miss rows: 93/94, 94/96, 94/96, 94/96 traces;
  reaches 50/55/65/64; medians 14.8/14.5/12.7/12.7 mm — exact text match.

### SmolVLA pilot (`derived.json["smol"]`, ANALYSIS.json)
- 12 paired seeds, shared `initial_state_sha256` between step-0/250 rows;
  successes 1/1 on seeds 18103011/18103003; only-successes 1/1.
- Controls 22,044; chunk queries 3,682; 24 episodes; 250 optimizer updates;
  126 validation forwards; spend 7,429.1 s eval / 509.2 s train (budget.used
  == per-row sums exactly).
- Final-distance medians 89.5 / 169.8 mm; paired median delta +101.1 mm;
  mins 12.4 / 10.5 mm; validation loss 2.491 → 0.592 on 63 rows.
- Totals base 11,024/11,024/8,947 legal/proposals/ood (mean final .0981);
  candidate 11,020/11,020/53 (mean final .1692).
- Promotion gate re-derived from `csv_rows`: paired_valid 12, net gain 0,
  distance_improved_10mm 2, block_moved_10mm 12, legal_rate 1.0 →
  `promote = false`; gate condition `net_success_gain_at_least_2` false.
- Stall range 262–830 over the 11 non-success 250-traces; ≤15 mm reach
  2/arm; trace mins 12.402 / 5.233 mm; checkpoint bytes 1,198,949,927.

### pi0 (`FINAL_BEHAVIOR.csv` + `LOCAL_RECOMPUTATION.json`)
- 12 episodes, 0 successes; home 6 + shift 6; ENVELOPE_REFUSAL 8 /
  TIMEOUT 4; 11/12 never within 15 mm; min dxy 8.648 mm.
- Controls 7,188; queries 1,206; updates 5,000.
- Per-checkpoint evaluations {0,250,500,1000,2000,3000,4000,5000}: all
  COMMITTED 0/12 except step 4000 NOT_RUN 0/0; 8 COMMITTED checkpoint
  receipts; final checkpoint bytes 2,439,062,161.

### Retained comparison (`BEHAVIOR_COMPARISON.csv`, `derived.json["old"]`)
- All 15 models' k/n and percent; all 15 Wilson 95 % bounds recomputed
  (CSV stores percent bounds, z = 1.95996…).

### Generated tables
- `numbers.tex`: all 61 macros match recomputed values (formatted
  thousands separators included).
- `success.tex`: Wilson interval text for all protocol rows; ACT rows
  correctly carry no interval (`---`).
- `retained.tex`: all 15 rows; `near_miss.tex`: all 7 rows;
  `cost.tex`: totals row per family; `identity.tex`: smol/pi0 bytes and
  the "618.9 MB" ACT text; `act.tex`, `provenance.tex` present;
  figure `images/success_by_stratum.png` vendored.

## NOT_RECOMPUTABLE in this clone (flagged, not failed)

1. `identity.act_bytes` source — needs `CONTRACT.json` under the Windows
   run root (`E:/doastraforgpt_three_lines_20261101/...`); the identity.tex
   text was verified against `derived.json` instead.
2. `SMOL_RUN` internals (`evaluation/*`, `PROMOTION_250.json`,
   `VALIDATION_0/250.json`, `BUDGET.json`) — Windows run root; every value
   they produce was instead recomputed from the vendored `ANALYSIS.json`
   (`rows`, `summary`, `validation`, `budget.used`, `registered_gate`).
3. `CHECKPOINT_INDEX.json` for pi0 — not vendored; final-checkpoint bytes
   verified via `LOCAL_RECOMPUTATION.json` (same COMMITTED receipt).
4. `verify_manuscript.py` provenance pass — needs 134 Windows-path
   provenance receipts; fails on a pristine clone (pre-existing gap).
5. `ACCEPTANCE054` sha256 proof binding — file vendored, digest not
   re-asserted here.
6. Figure pixel content of `success_by_stratum.png` — values checked at
   the table level only.

## Inputs

- `reports/three_lines_completion_20261104/act/` — `RAW48_ANALYSIS.json`,
  `continuation00[3-9]…/SCIENCE0NN.json` (029–062) + `ACCEPTANCE030–062`,
  `final_results/ACT_RESULTS.csv` + `ACT_SUMMARY.json`
- `reports/three_lines_completion_20261104/smol/final_analysis003/final_pilot_result001/ANALYSIS.json`
- `reports/three_lines_completion_20261104/pi0/{FINAL_BEHAVIOR.csv,LOCAL_RECOMPUTATION.json}`
- `reports/20261019_l1_envelope_paper_closeout_v1/BEHAVIOR_COMPARISON.csv`
- `papers/20261105_strong_model_comparison/{derived.json,make_tables.py,identity_table.py,tables/*.tex}`
