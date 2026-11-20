# Offline audit — recovery measurement package (480 receipts + suffix rows)

Package: `papers/20261031_component_attainment_rss2027` (recovery measurement /
component-attainment manuscript), plus suffix rows in
`plans/20261118_recovery_execution/OPENED_CASES_{001,002}.csv`.

Reproduce: `python3.11 -B devin/work/act/audit_recovery_claims.py`
(stdlib only; exit 0 = PASS; writes `audit_recovery_claims.json`).

Result: **84/84 checks PASS.**

This audit recomputes the *analysis-level* claims from the vendored compact
event tables. The receipt→NPZ sha256 binding, `source_digest` chain and Drive
overlay acceptance are already covered by
`devin/evidence/verify.py --group recovery`; here only the row-count binding
(480 `recovery` entries in `devin/evidence/EXTERNAL_INPUTS.json`) is checked.

## A. Primary 480-row partition — PASS

From `numerical/temporal_events.csv` (2,220 rows total), the `F3`/`Step4`
rows form the primary cohort:

- 480 rows = 2 studies × 2 heads (6101/6102) × 3 arms
  (baseline_h1 / baseline_te / baseline_h6) × 40 roots; every cell exactly 40.
- 80 physical roots, 160 head–root pairs; 480 unique receipt and trajectory
  paths; 480 entries under group `recovery` in `EXTERNAL_INPUTS.json`.
- All 480 `valid=1`, `initial_success=0`, both tolerances initially unmet
  (`initially_met=0` in `revision_20261118/audit.json` confirmed).

## B. Outcome table and stops — PASS

The recomputed 12-cell outcome table equals `audit.json["outcomes"]` and
`raw_audit.json["outcomes"]` exactly:

| study·head | h1 joint | te joint | h6 joint |
|---|---|---|---|
| F3 6101 | 3 | 18 | 18 |
| F3 6102 | 6 | 21 | 21 |
| Step4 6101 | 5 | 17 | 20 |
| Step4 6102 | 0 | 0 | 0 |

Category totals 129 joint_success / 49 yaw_only / 33 position_only /
12 both_unsynchronized / 257 neither_reached; stops 129 `first_joint_hit` /
351 `horizon` (all non-joint rows have `controls=1000`). Max distance
discrepancy 2.78e-17 m, `raw_yaw_pairs=0`, no recorded discrepancies, all five
raw verifier flags true.

## C. Paired transitions — PASS

Recomputed by pairing rows on `(study, model, root, condition)` across arms:

- h6→h1 outcome map equals `audit.json["h6_success_to_h1"]`.
- Losses 16 / 17 / 18 / 0 per cell (F3 6101, F3 6102, Step4 6101, Step4 6102);
  gains 1 / 2 / 3 / 0 → 51 lost, 6 gained, 35 of the lost reach neither
  tolerance; losses attaining both separately: 0, 0, 1.
- All 6 rows of `lost_successes.csv` (lost, gained, net, per-category splits)
  reproduce from `temporal_events.csv`.
- All `paired_intervals.csv` point differences reproduce per metric
  (joint_success, position_ever, yaw_ever, missing_marginal,
  both_unsynchronized); `root_clusters=40` and CI bounds bracket each point
  estimate (the bootstrap draws themselves need numpy/RNG parity — only point
  differences recomputed here).

## D. Manuscript pp arithmetic — PASS

- H1−H6 joint success: −37.5 pp in all three non-floor cells; Step4 6102 at
  floor (0/0/0).
- Missing-component failures (both_ever=0) increase +40/+40/+45 pp; async
  failures (both_unsynchronized) decrease −2.5/−2.5/−7.5 pp with count changes
  2→1, 1→0, 4→1.
- TE−H1: +37.5/+37.5/+30 pp; missing-component decrease 35/42.5/30 pp;
  Step4 6101 TE 17/40 vs H6 20/40; global 59 h6 successes.

## E. Nine suffix rows (OPENED_CASES) — PASS

`OPENED_CASES_002.csv`: 9 rows = roots mr-r06/r07/r08 ×
{ORIGINAL, SIBLING_BLOCK, OPPOSITE_DELTA}.

- ORIGINAL: all TIMEOUT @ control 1000 (0/3).
- SIBLING_BLOCK: all SUCCESS @ 412/258/294 (3/3).
- OPPOSITE_DELTA: TIMEOUT, TIMEOUT, SUCCESS @ 169 (1/3).
- Arithmetic: `cut + 6 = handback`; `remaining = 1000 − handback` ({838,862,868}).
- `OPENED_CASES_001.csv`: all 9 rows share identical prefix fields (cut,
  handback, handback position/yaw, cpu prefix sha); the 6 non-reflected rows
  are fully identical; only the 3 OPPOSITE_DELTA rows move from
  `AWAITING_GPU_CONTINUATION` to terminal endpoints — consistent with
  `SAME_STATE_MEASUREMENT.md` (0/3, 3/3, 1/3 and the handback values appear in
  the document).

## F. Secondary strata — PASS

- Study census: spatial_scan 1,520 (2 models × 38 conditions × 20 roots; 4
  initial-success rows excluded), F4 200, D1a 20.
- D1a teacher screen: categories 8 yaw_only / 6 joint / 6 async; yaw attained
  in all 20, position in 12.
- retained_events: 1,000 rows (10 models × 100); async/failure fractions
  2/50, 3/59 (compact heads), 8/66, 3/67 (native ACT), 4/29 (teacher); all
  initially unmet.
- diffusion_events: 592 valid per recipe; initial strata 40 position / 64 yaw /
  488 both-unmet per recipe; async fractions 64/573 → 22/479 (short recipe) and
  87/513 → 57/442 (long recipe); missing-component failures in the unmet
  stratum 457/479 and 385/442.
- `REPRODUCED.json`: valid_records 4,200 = 2,016 valid non-F4 temporal + 1,000
  retained + 1,184 diffusion; contrasts block fully recomputed.
- Manuscript text: all sampled quantitative claims appear verbatim.

## Not recomputable in this clone (flagged, not failed)

- NPZ/receipt geometry, `source_digest` chain, sha256 bindings — covered by the
  bundle verifier (`devin/evidence/verify.py --group recovery`), not duplicated.
- Bootstrap CI draws (seed 20261031, 10,000 resamples) — numpy-dependent; point
  estimates recomputed, bounds checked only for presence/bracketing.
- Sensitivity grid (9 tolerance cells, +7.5–52.5 pp claims) — the grid table is
  not vendored in `numerical/`; manuscript claim only.
