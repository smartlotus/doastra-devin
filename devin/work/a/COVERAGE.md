# A2 reproduction coverage report

Session `devin-09dc039f462341178ef4976e373a5d0f` — lane A, `codex/devin-a`.
Asserted by `reproduce_a2_stats.py` (156 checks, REPRODUCTION_PASS) over the 12 registered
inputs, plus `reproduce_a2_journals.py` (30 checks, JOURNAL_REPRODUCTION_PASS) which re-runs
the frozen derivation functions (`a2_commitment_diagnostic.compare/summarize`,
`scoped_pilot_analysis.pose_endpoints`) on the vendored raw journal archive
`devin/evidence/a_runtime/a2s_journals/EVIDENCE.tar.gz`.
plus `reproduce_a2_inputs.py` (16 checks, INPUTS_REPRODUCTION_PASS) verifying the
vendored input archives `inputs/NATIVE.tar` + `inputs/PROCESS.tar` (manifest digests,
pilot input-contract pins, PROCESS receipt sweep).
Machine-readable twin: `reproduction/COVERAGE.json`; hashes in `reproduction/INPUT_MANIFEST.json`.

## Summary

| Status | Claims | Share |
|---|---|---|
| REPRODUCED | 51 | bit-exact or count-exact from vendored inputs |
| PROVENANCE | 4 | declared/receipt claim; consistent, not recomputed offline |

Every claim reproducible from offline evidence is now asserted. No NOT_VENDORED or
PARTIALLY_REPRODUCED items remain.

## REPRODUCED (asserted by the scripts)

| Claim | Check(s) |
|---|---|
| planned roots 32 / head-cuts 64 / branch cells 192 | `planned roots`, `planned branch cells`, cut total in `identified` |
| observed normalized branch cells 129; dispositions 52/71/6 | `normalized denominator == 129`, `dispositions match registered` |
| observed normalized cuts 64 (43 covered + 21 uncovered) | `observed normalized cuts accounting` |
| per-arm normalized cells 43/43/43 | `normalized cells are 43 per arm` |
| all_strata matched 43h/22r + outcome_pairs (both comparators) | `* matched heads/roots`, `* outcome_pairs` |
| all_strata aligned counts 1/6/12/24/48 (43h, 42h, 42h, 42h, 37h) | `all_strata mechanism block identical` |
| short_before_six pair identity | `SHORT_BEFORE_SIX_PAIRS.json`: a2s-candidate-027/h6101, 4 shared controls, SUCCESS/SUCCESS, both comparators |
| equal_first_action disagreements 0, equal_schedule 8 / divergences 0 | `all_strata mechanism block identical` |
| gap medians: 5.0717mm command / peak pose [.02085,.01189] / end-of-block [.01544,.01189] | `all_strata mechanism block identical` |
| resolutions tables (3 eps × 7 counts, all_strata + primary + strata) | `* mechanism block(s) identical` |
| roots_with_opposite_head_outcomes 2/arm | `* opposite-head roots` |
| primary matched 35h/18r, outcome_pairs, opposite heads 2, six-obs 34 | `primary *` (7 checks) |
| **all 8 strata** × 2 comparators matched tables | 48 `stratum *` checks |
| per-stratum identification bounds {lower,upper,point} both contrasts | 16 `stratum * bounds` checks |
| per-stratum label_support | 16 `stratum * label_support` checks |
| per-stratum cut_dispositions (incl. 19/2 split: PARENT_SUCCESS ×3 cells) | `stratum * cut_dispositions from HEAD_RESULT` (8 checks) |
| per-stratum branch_dispositions incl. non-normalized cells | `stratum * branch_dispositions from journals` (8 checks) |
| cut dispositions 43 ELIGIBLE / 19 CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS / 2 INVALID_INITIAL + 63 non-normalized cell identities | `cut dispositions reproduce`, `63 non-normalized cell identities`, `CUT_DISPOSITIONS.json` |
| eligible/excluded primary roots 17/7, labels {tie:16,pos:1}, tie_fraction, strata_with_nonzero, split_support | gate checks (6) |
| predictor_admission: 11 check booleans, failed_conditions, decision status, thresholds | `admission *` (4 checks) |
| contrasts primary [0.0417], sequence_vs_first [0.0694] (Fraction-exact) | `observed * contrast` |
| bootstrap seed/replicates/unit, empty draws [0,20,0,314,28,1551], both endpoint envelopes — bit-exact | `bootstrap *` (4 checks) |
| COST_REPORT counts (9 counters) + archive receipts | `cost report *` + `per-shard BUDGET counts sum to COST_REPORT totals` |
| pose_diagnostics 129 branches, bands 73/67/52, flag disagreements 2 | `pose_diagnostics reproduce` |
| statistics metadata (heads/arms/primary_strata), no-replay/no-training flags | `statistics metadata fields`, `no replay/training flags` |
| prospective signal baseline: 11 divergent / 7 transient / 4 sustained of 43 FIRST pairs | `prospective_signal_check.py --journals reproduction/A2S_SIGNAL_JOURNALS.json` |
| NATIVE.tar + PROCESS.tar manifest bindings (38 + 134 members, bytes+sha256) | `* manifest covers every member once`, `* all member digests match manifest` |
| pilot input-contract pins satisfied byte-exact (human_env.xml, info.json, env_gym_ee.py, helper.py) | `native input pin satisfied *` (4 checks) |
| so100-pusht meta vendored (info/stats/tasks + 7 episode parquets) | `so100-pusht meta members present`, `episode parquets vendored` |
| PROCESS receipt sweep: 89 report JSONs parse, receipt-class files declare terminal status, non-manifest sha pins zero conflicts | `all PROCESS report JSON parses`, `every receipt-class *`, `non-manifest receipt pins agree` |

## PROVENANCE

| Claim | Basis |
|---|---|
| COST_REPORT active_seconds 3794.88 + per-shard seconds | `ACTIVE_SECONDS_LEDGER.json`: BUDGET.json counts reconcile; journal head-op seconds (1809.17s total) emitted as derived lower bound. The registered per-shard values come from `THROUGHPUT_RESULT.json`, an outer-archive member not in the vendored PROCESS set — receipt-consistent, not recomputed |
| FULL_BYTE_SHA256_PASS (8 archives) | verified by R0 at Drive download; receipt `devin/work/r0/DRIVE_A2_READBACK.json` on `codex/devin-r0` (`BYTE_RECEIPT_NOTE.json`) |
| clustered_unit, interval_kind, no_new_* flags, independent_unit | registered config fields; replay/training flags asserted separately |
| scientific_interpretation prose | consistent with reproduced contrasts/intervals |

## Missing inputs — all closed in pkg8

The six-item manifest was closed by `EVIDENCE.tar.gz` (sha256
`675f9b81…5ecb`, vendored by R0 on `codex/devin-r0`). Journal-derived tables now
vendored: `CUT_DISPOSITIONS.json`, `SHORT_BEFORE_SIX_PAIRS.json`,
`A2S_SIGNAL_JOURNALS.json`, `ACTIVE_SECONDS_LEDGER.json`, `JOURNAL_RESULT.json`,
`BYTE_RECEIPT_NOTE.json`.
