# A2 reproduction coverage report

Session `devin-09dc039f462341178ef4976e373a5d0f` — lane A, `codex/devin-a`.
Asserted by `reproduce_a2_stats.py` (76 checks, REPRODUCTION_PASS) over 12 vendored inputs
(hashes in `reproduction/INPUT_MANIFEST.json`). Machine-readable twin: `reproduction/COVERAGE.json`.

## Summary

| Status | Claims | Share |
|---|---|---|
| REPRODUCED | 30 | bit-exact or count-exact from vendored inputs |
| PARTIALLY_REPRODUCED | 5 | aggregate derivable, per-item identity not vendored |
| NOT_VENDORED | 11 | need raw journal rows or archive bytes |
| PROVENANCE | 3 | declared metadata; consistent, not recomputed |

## REPRODUCED (asserted by the script)

| Claim | Check(s) |
|---|---|
| planned roots 32 / head-cuts 64 / branch cells 192 | `planned roots`, `planned branch cells`, cut total in `identified` |
| observed normalized branch cells 129; dispositions 52/71/6 | `normalized denominator == 129`, `dispositions match registered` |
| per-arm normalized cells 43/43/43 | `normalized cells are 43 per arm` |
| all_strata matched 43h/22r + outcome_pairs (both comparators) | `* matched heads/roots`, `* outcome_pairs` |
| all_strata aligned["1"] 43h/22r; aligned["6"] 42h/22r (identity 43−1) | matched checks + short_before_six identity |
| roots_with_opposite_head_outcomes 2/arm | `* opposite-head roots` |
| primary matched 35h/18r, outcome_pairs, opposite heads 2, six-obs 34 | `primary *` (7 checks) |
| 6 primary strata × 2 comparators matched tables | 36 `stratum *` checks |
| eligible/excluded primary roots 17/7, labels {tie:16,pos:1}, tie_fraction, strata_with_nonzero, split_support | gate checks (6) |
| predictor_admission: 11 check booleans, failed_conditions, decision status, thresholds | `admission *` (4 checks) |
| contrasts primary [0.0417], sequence_vs_first [0.0694] (Fraction-exact) | `observed * contrast` |
| bootstrap seed/replicates/unit, empty draws [0,20,0,314,28,1551], both endpoint envelopes — bit-exact | `bootstrap *` (4 checks) |
| strata root_eligibility counts | `strata eligibility counts` |
| COST_REPORT counts (9 counters) + archive receipts | `cost report *` (2 checks) |
| pose_diagnostics.branches_with_controls 129 | equals normalized cells |

## PARTIALLY_REPRODUCED

| Claim | Gap |
|---|---|
| observed_normalized_cuts 64 | 43 covered heads verified; 21 uncovered heads' status identity needs cut rows |
| cut_dispositions 43/19/2 | ELIGIBLE=43 asserted; the 19/2 split needs per-head cut statuses |
| short_before_six {SUCCESS/SUCCESS:1} | count derived by identity; pair identity needs shared-control counts |
| non-primary strata matched tables | same code path, not asserted this package |
| per-stratum label_support / cut_dispositions / branch_dispositions | label_support derivable from reproduced labels; dispositions need cut statuses |

## NOT_VENDORED

| Claim | Needed |
|---|---|
| aligned_counts 12/24/48 (incl. 48 = 37h/20r) | per-head shared-controls counts |
| equal_first_action_pose_or_hash_disagreements 0 | first-action pose/hash journal fields |
| equal_schedule_pair_count 8, divergences 0 | planned schedule data per pair |
| six_control_median_max_command_gap_mm 5.0717 | delivered command gaps |
| six_control + end_of_block median pose gaps | per-control pose qpos rows |
| resolutions tables (3 eps × 7 counts) | pose gaps + shared-control counts |
| primary aligned 12/24/48 + which pair is short | shared-control counts |
| COST_REPORT active_seconds (3794.88 + per-shard) | per-shard seconds ledger |
| FULL_BYTE_SHA256_PASS archive byte equality | the 8 .tar.gz archives (Drive) |
| pose_diagnostics bands 73/67/52 + 2 flag disagreements | band flags + native cached fields |

## Missing-input manifest (exact asks)

1. **Per-head cut disposition table** `(root_id, head → status)` — s01–s08 archives (file_ids in each `VERIFICATION.durable`). Closes: 63 non-normalized cell identities, 19/2 cut split, per-stratum cut/branch dispositions.
2. **Per-head `shared_controls_up_to_48` counts** — same archives. Closes: short_before_six identity, aligned_counts 12/24/48.
3. **Per-pair delivered command gaps + per-control pose block-gap table** — same archives or a derived table. Closes: all gap medians, equal_schedule/equal_first_action counts, resolutions tables, sustained-divergence prospective baseline.
4. **Per-shard `active_seconds` ledger** — archive budgets. Closes: cost seconds.
5. **The eight `.tar.gz` archives** — Drive file_ids in `VERIFICATION.durable`. Closes: byte-integrity verification.
6. **Per-branch band flags + native cached site/body fields** — archives. Closes: pose_diagnostics band counts + flag disagreements.
