# Offline audit — F4 stratum, sensitivity grid and checkpoint chain

Package: `papers/20261031_component_attainment_rss2027`, third act-lane audit
(extends `audit_recovery_claims.py` which covered the primary 480).

Reproduce: `python3.11 -B devin/work/act/audit_f4_claims.py`
(stdlib only; exit 0 = PASS; writes `audit_f4_claims.json`).

Result: **58/58 checks PASS, 6 items recorded NOT_RECOMPUTABLE.**

## A. F4 learning-intervention stratum — PASS

From `temporal_events.csv`: 200 rows = 20 roots × 10 arms, all `home`, all
valid, all both-tolerances-initially-unmet. Arm set is exactly the ten
learning-intervention variants (`execution_aligned_*`, `uniform_dense_*`,
`old_fte_*`, with `_te` suffixed aggregation arms) — disjoint from the three
`baseline_*` interface arms and from all 80 primary roots, consistent with the
manuscript's "later learning-intervention archive with changed weights is
excluded from the primary interface analysis".

Quantitative claims (text lives in the companion
`papers/20261031_encoder_reuse_submission/supplement.tex` §S5, per
`revision_20261118/REPRODUCTION.md`):

- H6 counts 9→1 at seed 6101 (`uniform_dense_6101` 9/20 → `execution_aligned_6101` 1/20; −40 pp) ✓
- 0→0 at seed 6102 (both arms 0/20) ✓
- All four new-head TE entries 0/20; `old_fte` reference 0/20 both seeds ✓
- Outcome census: 125 neither / 48 yaw_only / 13 position_only / 4 async / 10 joint
- Episode totals 240 / 200 / 240 for F3 / F4 / Step4 ("receipt recount" claim) ✓

## B. Pool disjointness and twelve-count cross-check — PASS

- Step4 roots disjoint from F3 roots; all 480 primary rows are `home`.
- All twelve primary success counts recomputed match the companion's S5
  table verbatim: F3 6101 (H6 18, H1 3, TE 18), F3 6102 (21, 6, 21),
  Step4 6101 (20, 5, 17), Step4 6102 (0, 0, 0) — the "checked one-for-one"
  cross-manuscript claim holds.

## C. Spatial scan and D1a strata — PASS

- Scan: 1,520 = 2 models × 38 conditions × 20 roots; kinds 13 target + 12
  joint + 12 object + 1 home per model; offsets include regular 10/20/40 mm
  and the −51.7 mm asymmetric probe; 4 initial-success rows excluded.
- After the both-unmet filter: 683 records per model; asynchronous cases 63
  (act_a2) and 65 (diffusion) — the manuscript numbers.
- D1a teacher screen: 4 roots × 5 conditions (home + 4×30 mm shifts); roots
  ⊆ retained identifier set; all valid+unmet; categories 8 yaw_only / 6
  joint / 6 async; attainment yaw 20 / position 12 / joint 6; failures 14.

## D. Sensitivity grid (vendored `numerical/sensitivity_grid.csv`) — PASS

72 rows = 9 tolerance cells (10/15/20 mm × 3/5/7°) × 4 head–pool comparisons
× 2 strata. Per-row arithmetic fully reproduces:

- every `*_h1_minus_h6_pp` = (h1−h6 counts)/n×100 across the three metrics
- shared-success identity h1_count−h1_only = h6_count−h6_only
- lost-success category split sums; `lost_neither_fraction` values

Manuscript claims verified: missing-component increases range +7.5–40,
+7.5–52.5, +17.5–45 pp for the three non-floor comparisons; direction
positive in all nine cells; Step4 6102 all-zero. The
`both_initially_unsatisfied` stratum legitimately shrinks to n∈[36,40] under
tighter thresholds; the direction persists there too, floor cell stays zero.

## E. Checkpoint and verification chain — PASS

- `checkpoint.json`: all recorded evidence paths exist; entry 1's
  "480 records, 129 first hits and 351 timeouts" matches audit.json/raw
  stops; entry 2's "480 digests and 480 receipts, zero differences" matches
  raw_audit (`discrepancies: []`); both `reproduce.py` and `reproduce_raw.py`
  vendored.
- `revision_20261118/manuscript.pdf`: 9 page objects (byte-level count —
  consistent with "nine nonblank pages").
- `VERIFICATION_SUMMARY.json`: `pdf_sha256` matches `manuscript.pdf`
  byte-for-byte; `source_sha256` matches `manuscript.tex`; `valid_records`
  4,200 reproduced (2,016 valid non-F4 temporal + 1,000 retained + 1,184
  diffusion); `new_training_or_rollouts: 0`.

## NOT_RECOMPUTABLE in this clone (recorded, not failed)

- Six `rendered_pages` PNGs — only hashes recorded, files unvendored.
- `reproduce_raw.py` NPZ pass — needs the original 480 NPZ + receipts; only
  the event table is vendored (covered by `devin/evidence/verify.py --group recovery`).
- Bootstrap CI draws (seed 20261031, 10,000 resamples) — numpy RNG parity;
  point differences already recomputed in `audit_recovery_claims.py`.
- Registration audit vs 25 development-pool manifests (supplement.tex S5
  reference; manifests unvendored).
- PyMuPDF "nine nonblank pages" visual inspection — byte-level page count
  substituted.
- Top-level `manuscript.pdf` page count — compressed object streams; the
  sha256 binding verifies the file instead.
