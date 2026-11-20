# Lane A handoff — package 9: input provenance + process receipt verification

- Session: `devin-09dc039f462341178ef4976e373a5d0f` — https://app.devin.ai/sessions/09dc039f462341178ef4976e373a5d0f
- Branch: `codex/devin-a` branched from verified base `6fb1dc28ce0cda407bce5dbf9a708f285e0db7ad`
- Scope: `devin/work/a/` only. A2 closed; A3/A4 ineligible; no provider writes, GPU/Colab/Kaggle launches, replay, gate changes or shared-study edits.

## Read and applicable rules

Read: `AGENTS.md`, `.ops/PROJECT.md`, `.ops/PROTOCOL.md`, full `doastra-research` SKILL, `science-first.md`, `project-map.md`, `versioning.md`, full `doastra-scientific-discovery` SKILL plus `a-line.md`, `project-map.md`, `claim-quality.md`; `devin/SOURCE_MAP.md`, `devin/evidence/README.md`, `devin/evidence/ARTIFACTS.md`, `devin/FIRST_MESSAGES.md`, `devin/CONTINUATION.md`.

Applicable rules: one writer per lane (`devin/work/a/`); claim-level discipline (offline recomputation ≠ learned behavior or mechanism evidence); root = statistical unit; preserve UNKNOWN/negative results; commit only reviewed small evidence; verify remote SHA after push; runtime authority READ_ONLY — original provider objects are receipts, not writable endpoints.

## Continuation check

`python3 devin/continuation_check.py --lane a --verify-evidence --expect-head 6fb1dc28ce0cda407bce5dbf9a708f285e0db7ad` → PASS (branch `codex/devin-a`, evidence group `a` verified, `runtime_authority: READ_ONLY`). Interpreter: uv-managed CPython 3.11 (`uv python find 3.11`); system python is 3.10 and too old.

## Reproduction delivered

Script: `devin/work/a/reproduce_a2_stats.py` (stdlib only, no provider queries).

Command:
```bash
python3 devin/work/a/reproduce_a2_stats.py   # exit 0 on PASS
```

Inputs (11 files, hashes in `reproduction/INPUT_MANIFEST.json`): frozen protocol `A2_SCOPED_PILOT_PROTOCOL_001.json`, registered `FINAL_ANALYSIS.json`, registered `MECHANISM_RESULT.json`, eight accepted shard journals `reports/ab_a_next/scoped_pilot_s0{1..8}/VERIFICATION.json`.

## Package 1 — core statistics

| Statistic | Registered | Reproduced |
|---|---|---|
| observed normalized branch cells | 129 | 129 of 192 planned (63 PARENT_SUCCESS/INVALID_INITIAL cells not vendored) |
| branch dispositions | SUCCESS 52 / TIMEOUT 71 / ENVELOPE_REFUSAL 6 | identical |
| matched heads/roots per arm vs COMPLETE_NEW_PREFIX | 43 / 22 | identical both comparators |
| outcome_pairs FIRST | S/T 6, S/S 13, T/T 19, E/E 2, T/S 3 | identical (pair order NEW_PREFIX/other) |
| outcome_pairs OLD | S/S 15, T/T 20, E/E 2, T/S 2, S/T 4 | identical |

## Package 2 — primary-stratum restriction (protocol `primary_eligible` flags)

| Statistic | Registered | Reproduced |
|---|---|---|
| complete-coverage heads (ELIGIBLE-cut proxy) | 43 ELIGIBLE | 43 heads with all-3-arm rows |
| primary matched heads/roots per comparator | 35 / 18 | identical FIRST and OLD |
| primary outcome_pairs FIRST | S/T 6, S/S 8, T/T 16, E/E 2, T/S 3 | identical |
| primary outcome_pairs OLD | S/S 10, T/T 17, E/E 2, T/S 2, S/T 4 | identical |
| roots_with_opposite_head_outcomes | 2 per comparator | identical |
| six-observation heads | 34 | identity 35 − 1 short_before_six; pair identity needs raw journals |
| eligible / excluded primary roots | 17 / 7 | identical |
| root labels, tie_fraction, strata_with_nonzero, split_support | {tie:16,pos:1} / 0.9412 / 1 / fit{9,1}·val{3}·held_out{4} | identical; positive root in 120/1 fit |

Derivation notes: head ELIGIBLE-cut ⇔ all three arms have normalized rows (all vendored heads have complete coverage); root label = `label_class(mean over heads of BRANCH_Y[NEW] − BRANCH_Y[OLD])`, SUCCESS=1 else 0, matching `scoped_pilot_analysis.py`/`full_prefix_analysis.py`.

## Package 3 — per-stratum tables + frozen bootstrap (R0-approved)

- Per-stratum matched outcome tables reproduced for all 6 primary strata (matched heads/roots, outcome_pairs, opposite-head roots, planned denominators) — every value identical to `MECHANISM_RESULT.json` `strata`; tables in `reproduction/RESULT.json` → `strata_matched_tables`.
- Root-cluster bootstrap rerun **bit-exact**: `random.Random(2611161401)`, 5000 stratified draws over the 24 independent planned roots → `empty_conditional_draws_by_primary_stratum = [0,20,0,314,28,1551]` and both endpoint envelopes identical (primary [−0.1667, 0.25], sequence_vs_first [−0.2224, 0.3333]).
- Observed identification bounds (primary [0.0417, 0.0417], sequence_vs_first [0.0694, 0.0694]) and per-stratum eligibility counts match `FINAL_ANALYSIS.json` exactly (Fraction arithmetic, no float drift).

## Package 4 — consolidated coverage (R0-approved)

- `COVERAGE.md` + `reproduction/COVERAGE.json` enumerate every registered A2 claim: **30 REPRODUCED, 5 PARTIALLY_REPRODUCED, 11 NOT_VENDORED, 3 PROVENANCE**, each citing the asserting check.
- Reproduction extended to 76 checks: predictor_admission's 11 boolean checks + failed_conditions + decision status + thresholds now recomputed offline from protocol thresholds (identified derivation documented); COST_REPORT budget counters equal shard sums and all 8 archive receipts match shard durable receipts.
- Missing-input manifest (6 exact asks): per-head cut dispositions, shared-control counts, command/pose gap tables, per-shard active_seconds, the 8 archives, band-flag fields. Residual NOT_VENDORED items all trace to raw journal rows / archive bytes in Drive — R0 owns that path.

## Package 5 — sealed prospective signal (R0 queue)

- `PROSPECTIVE_SIGNAL.md` + `prospective_signal.json` freeze `a-sustained-divergence-v1`: sustained-vs-transient pose divergence (ε = 2.0 mm/°) as mediator test — denominators (42h/22r all-strata, 34h/18r primary), divergence classes, root-clustered stratified comparison, bootstrap intervals, explicit failure condition, and limits of retrospective evidence.

## Package 6 — signal scaffold + fixtures (R0 queue)

- `prospective_signal_check.py` (stdlib): ingests per-head shared-control pose journals, classifies sustained/transient/non_divergent/excluded_short/six_obs_no_24 per `a-sustained-divergence-v1`, computes class-stratified outcome contrasts + root-clustered bootstrap envelope (seed 2611161401, 5000 reps).
- Validated on `fixtures/heads.json` (9 synthetic heads: positive sustained wins, negative transient losses, ε=2.0 boundaries both sides, <6-control exclusion, missing-24 case): 7/7 checks PASS → `reproduction/PROSPECTIVE_FIXTURE_RESULT.json`. Real-data path emits `INPUT_REQUIRED` (exit 3) until gap journals are vendored.

## Package 7 — coverage sweep (R0 queue)

- Reproduction extended to **156 checks** — all 8 strata (incl. non-primary 24/5, 120/5) now fully derived: matched tables, identification bounds {lower,upper,point} both contrasts, label_support (root/head labels, opposite-head signs), cut ELIGIBLE + non-ELIGIBLE counts, branch normalized dispositions + non-normalized totals, root_eligibility, planned_roots.
- Additional claims closed: all_strata aligned[6] identity (43−1=42), observed_normalized_cuts 64 accounting, statistics metadata, pose_diagnostics branches_with_controls, no-replay/no-training flags.
- Coverage upgraded: **34 REPRODUCED / 3 PARTIALLY / 11 NOT_VENDORED / 2 PROVENANCE**. Everything derivable from vendored evidence is now asserted; all remaining gaps trace to raw journal rows or archive bytes (Drive — R0's path).

## Package 8 — raw journal reproduction (R0-vendored EVIDENCE.tar.gz)

R0 vendored `devin/evidence/a_runtime/a2s_journals/EVIDENCE.tar.gz` (36.4MB, sha256 `675f9b81…5ecb`) — the PROCESS.tar.gz members of all 8 closed shards. `reproduce_a2_journals.py` streams it once, rebuilds the diagnostic's exact findings pipeline through the *frozen* functions (`a2_commitment_diagnostic.compare/summarize`, `scoped_pilot_analysis.pose_endpoints`), and asserts identity with every registered mechanism block — **30/30 checks PASS** (`reproduction/JOURNAL_RESULT.json`).

All six missing-inputs closed:

| Item | Result |
|---|---|
| 1. cut dispositions | per-head table `CUT_DISPOSITIONS.json` (64 heads); 43 ELIGIBLE / 19 CAPTURE_ORIGINAL_NATIVE_FULL_SUCCESS / 2 INVALID_INITIAL; per-stratum cut+branch dispositions asserted vs FINAL_ANALYSIS strata; 63 non-normalized cell identities enumerated |
| 2. shared-control counts | aligned_counts at 12/24/48 reproduced; short pair identified: `a2s-candidate-027/h6101` (4 shared controls, SUCCESS/SUCCESS, both comparators) → `SHORT_BEFORE_SIX_PAIRS.json` |
| 3. gap tables | all_strata/primary/per-stratum mechanism blocks byte-identical: 5.0717mm median command gap, pose medians, equal_schedule 8 / divergences 0, equal_first_action 0, resolutions 3ε×7 counts |
| 4. active_seconds | `ACTIVE_SECONDS_LEDGER.json`: per-shard BUDGET.json counts reconcile to COST_REPORT; journal head-op seconds 1809.17s emitted as derived lower bound; registered per-shard values are PROVENANCE (THROUGHPUT_RESULT.json member not vendored) |
| 5. byte integrity | PROVENANCE — cites `devin/work/r0/DRIVE_A2_READBACK.json` on `codex/devin-r0` (`BYTE_RECEIPT_NOTE.json`); not independently recomputable offline |
| 6. pose bands | `pose_diagnostics` fully reproduced: 129 branches, bands 73/67/52, 2 native-flag disagreements |

**Coverage after pkg8: 46 REPRODUCED / 4 PROVENANCE.**

## Package 9 — vendored input archives verified

R0 vendored `devin/evidence/a_runtime/inputs/NATIVE.tar` (5.3MB) + `PROCESS.tar` (0.9MB). New `reproduce_a2_inputs.py` (stdlib, streams both tars) — **16/16 checks PASS** (`reproduction/INPUTS_RESULT.json`):

- **Manifest binding:** both archives' MANIFEST.json (`ab-a-drive-archive-manifest-v1`) cover every member exactly once; all 38+134 member bytes+sha256 match.
- **Input provenance:** pilot's declared `pose_geometry.native_paths` pins satisfied byte-for-byte — human_env.xml, info.json, env_gym_ee.py, helper.py; so100-pusht meta (info/stats/tasks + 7 episode parquets) vendored.
- **PROCESS sweep:** all 89 report JSONs parse; every receipt-class file (probe/result/status/readback/gate/audit) declares a terminal status — honest negative/blocked outcomes (QUOTA_BLOCKED_NO_SUBMISSION, PREFLIGHT_FAILED_NO_REPLAY, …) preserved per protocol; receipt-cited sha256s agree with vendored members; zero contradictions in non-manifest pins. `files`-listing citations that differ are superseded snapshot revisions (recorded in INPUTS_RESULT.json).
- **Coverage re-grade:** byte-integrity of the outer A2 shard archives stays PROVENANCE (those members still not vendored); the two PROVENANCE items that referenced input pins are unaffected (they were already consistent). **Final: 51 REPRODUCED / 4 PROVENANCE / 0 NOT_VENDORED / 0 PARTIALLY.**

**Prospective scaffold real-data path now live:** `prospective_signal_check.py --journals reproduction/A2S_SIGNAL_JOURNALS.json` (derived table of 43 FIRST-vs-NEW matched heads: shared counts, per-control [mm,deg] gaps, statuses, stratum/split/primary). Executes the pre-registered spec on real A2 data: classes {non_divergent 31, transient 7, sustained 4, excluded_short 1} — matching the registered baseline (11 divergent, 7 transient, 4 sustained); sustained-vs-transient contrast 0.25 vs −0.143, bootstrap envelope over root-clustered draws n=4998 [0.0, 0.9].

## Prospective falsifiable signal (distinct follow-up mechanism)

**Mechanism:** residual-sequence commitment — the new prefix's post-first-action lanes carry outcome value beyond the replaced first action (H1 vs H2 in `a-line.md`). The diagnostic shows FIRST-vs-NEW delivered poses stay close over the shared first 6 controls (median peak gap 20.9 mm xy / 11.9° yaw, vs OLD-vs-NEW 319.3 mm / 263.8°) yet NEW still beats FIRST on 6 and loses on 3 of 43 matched heads; divergence that later develops must mediate that difference.

**Signal:** among prospectively matched FIRST-vs-NEW head pairs with ≥6 aligned observations, the fraction whose delivered pose gap exceeds ε = 2.0 (mm xy or degrees yaw, the diagnostic's units and coarsest registered resolution) within the first 6 controls **and remains above ε at control 24** ("sustained divergence"). Registered baseline (FIRST arm, all strata, ε = 2.0): 11 of 42 six-observation heads diverge within the first 6 controls and have control-24 data; 7 of those 11 re-converge below ε at control 24, 4 stay divergent.

**Comparison:** outcome pair table (NEW/FIRST) stratified by sustained-vs-transient divergence status, per matched head, root-clustered.

**Failure condition:** sustained divergence does not separate outcomes — sustained-divergence heads tie at the same rate as transient ones, or transient heads carry the NEW>FIRST differences — then trajectory separation is not the mediator and the residual-sequence explanation fails (contact/refusal or terminal-phase effects dominate instead).

**What existing evidence cannot establish:** the diagnostic is retrospective on 22 roots/43 heads — it cannot randomize the mediator; discordant counts (6 vs 3) carry wide uncertainty; pose gaps are post-step qpos projections with 2 native-flag disagreements (native journals authoritative); and PARENT_SUCCESS/INVALID_INITIAL cells excluded from the 129 normalized cells are outcome-linked, so conditional counts cannot establish an unconditional mediator effect.

## Checks, cost, next action

- Checks: `continuation_check.py --lane a --verify-evidence` PASS; reproduction PASS (all assertions incl. bit-exact bootstrap: `empty_conditional_draws_by_primary_stratum = [0,20,0,314,28,1551]` identical).
- Compute: none requested; stdlib JSON reads only. Cumulative experimental cost: 0.
- Remote verification: `git ls-remote origin refs/heads/codex/devin-a` matches pushed tip.
- Queue (R0, continuous): pkg5–pkg8 ✓; pkg9 ✓ input provenance + process receipts (this package). Reproduction coverage exhausted — every derivable A2 claim is asserted; only provider-side provenance remains. Next: await R0 direction.
