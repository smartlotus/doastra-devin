# A2 reproduction coverage report

Session `devin-09dc039f462341178ef4976e373a5d0f` — lane A, `codex/devin-a`.
Asserted by `reproduce_a2_stats.py` (156 checks, REPRODUCTION_PASS) over 12 vendored inputs
(hashes in `reproduction/INPUT_MANIFEST.json`). Machine-readable twin: `reproduction/COVERAGE.json`.

## Summary

| Status | Claims | Share |
|---|---|---|
| REPRODUCED | 34 | bit-exact or count-exact from vendored inputs |
| PARTIALLY_REPRODUCED | 3 | aggregate derivable, per-item identity not vendored |
| NOT_VENDORED | 11 | need raw journal rows or archive bytes |
| PROVENANCE | 2 | declared metadata; consistent, not recomputed |

## REPRODUCED (asserted by the script)

| Claim | Check(s) |
|---|---|
| planned roots 32 / head-cuts 64 / branch cells 192 | `planned roots`, `planned branch cells`, cut total in `identified` |
| observed normalized branch cells 129; dispositions 52/71/6 | `normalized denominator == 129`, `dispositions match registered` |
| observed normalized cuts 64 (43 covered + 21 uncovered) | `observed normalized cuts accounting` |
| per-arm normalized cells 43/43/43 | `normalized cells are 43 per arm` |
| all_strata matched 43h/22r + outcome_pairs (both comparators) | `* matched heads/roots`, `* outcome_pairs` |
| all_strata aligned["1"] 43h/22r; aligned["6"] 42h/22r (identity 43−1) | `all_strata aligned[6] identity` |
| roots_with_opposite_head_outcomes 2/arm | `* opposite-head roots` |
| primary matched 35h/18r, outcome_pairs, opposite heads 2, six-obs 34 | `primary *` (7 checks) |
| **all 8 strata** × 2 comparators matched tables | 48 `stratum *` checks |
| per-stratum identification bounds {lower,upper,point} both contrasts | 16 `stratum * bounds` checks |
| per-stratum label_support (exact_root_labels, head_labels, opposite_head_signs) | 16 `stratum * label_support` checks |
| per-stratum cut ELIGIBLE + non-ELIGIBLE counts, planned_roots, root_eligibility | 24 `stratum * cut/planned/eligibility` checks |
| per-stratum branch normalized dispositions + non-normalized cell totals | 16 `stratum * branch` checks |
| eligible/excluded primary roots 17/7, labels {tie:16,pos:1}, tie_fraction, strata_with_nonzero, split_support | gate checks (6) |
| predictor_admission: 11 check booleans, failed_conditions, decision status, thresholds | `admission *` (4 checks) |
| contrasts primary [0.0417], sequence_vs_first [0.0694] (Fraction-exact) | `observed * contrast` |
| bootstrap seed/replicates/unit, empty draws [0,20,0,314,28,1551], both endpoint envelopes — bit-exact | `bootstrap *` (4 checks) |
| COST_REPORT counts (9 counters) + archive receipts | `cost report *` (2 checks) |
| pose_diagnostics.branches_with_controls 129 | `pose_diagnostics branches_with_controls` |
| statistics metadata (heads/arms/primary_strata), no-replay/no-training flags | `statistics metadata fields`, `no replay/training flags` |

## PARTIALLY_REPRODUCED

| Claim | Gap |
|---|---|
| cut_dispositions 43/19/2 + per-stratum splits | ELIGIBLE + non-ELIGIBLE totals asserted per stratum; the 19/2 per-status split and per-head identity need cut rows |
| short_before_six {SUCCESS/SUCCESS:1} | count derived by identity; pair identity needs shared-control counts |
| per-stratum branch_dispositions non-normalized split | totals asserted (e.g. 24/5: 6 INVALID_INITIAL cells); per-status attribution needs cut rows |

## NOT_VENDORED

| Claim | Needed |
|---|---|
| aligned_counts 12/24/48 (incl. 48 = 37h/20r), primary horizons, which pair is short | per-head shared-controls counts |
| equal_first_action_pose_or_hash_disagreements 0 | first-action pose/hash journal fields |
| equal_schedule_pair_count 8, divergences 0 | planned schedule data per pair |
| six_control_median_max_command_gap_mm 5.0717 | delivered command gaps |
| six_control + end_of_block median pose gaps | per-control pose qpos rows |
| resolutions tables (3 eps × 7 counts) | pose gaps + shared-control counts |
| COST_REPORT active_seconds (3794.88 + per-shard) | per-shard seconds ledger |
| FULL_BYTE_SHA256_PASS archive byte equality | the 8 .tar.gz archives (Drive) |
| pose_diagnostics bands 73/67/52 + 2 flag disagreements | band flags + native cached fields |

## Missing-input manifest (exact asks)

1. **Per-head cut disposition table** `(root_id, head → status)` — s01–s08 archives (file_ids in each `VERIFICATION.durable`). Closes: 63 non-normalized cell identities, 19/2 cut split, per-stratum disposition splits.
2. **Per-head `shared_controls_up_to_48` counts** — same archives. Closes: short_before_six identity, aligned_counts 12/24/48.
3. **Per-pair delivered command gaps + per-control pose block-gap table** — same archives or a derived table. Closes: all gap medians, equal_schedule/equal_first_action counts, resolutions tables, sustained-divergence prospective baseline.
4. **Per-shard `active_seconds` ledger** — archive budgets. Closes: cost seconds.
5. **The eight `.tar.gz` archives** — Drive file_ids in `VERIFICATION.durable`. Closes: byte-integrity verification.
6. **Per-branch band flags + native cached site/body fields** — archives. Closes: pose_diagnostics band counts + flag disagreements.
