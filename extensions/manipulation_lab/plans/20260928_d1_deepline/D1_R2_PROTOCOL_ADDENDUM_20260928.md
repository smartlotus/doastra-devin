# D1 r2 Protocol Addendum — ADOPTED

Date: 2026-09-28 23:1x (+08) · Applies to: CubePlace D1 deep-band confirmation arm, execution revision r2
Adopted by: the planning decisions in `plans/20260928_v02_staged/NEXT_AFTER_03_05.md` §4
(semantic digest `6ced1f88c149361a…`).
This addendum **adds** dispositions and disclosures. It does not restate, edit or supersede any
threshold, and it does not authorise any GPU execution.

## Byte-preservation binding

`plans/20260928_d1_deepline/D1_PREREGISTRATION.md` is preserved byte-for-byte and unchanged since the
Stage04 snapshot:

| File | semantic (line-ending-normalised) | raw bytes | endings on disk |
|---|---|---|---|
| `D1_PREREGISTRATION.md` | `919c95f0f788bc2c…` | `919c95f0f788bc2c…` | lf |
| r2 module `src/manipulation_lab/d1_execution.py` | `506609d6d6753c85…` | `506609d6d6753c85…` | lf |
| r2 driver `scripts/run_d1_deepline_arm_20260928_r2.py` | `cc13c9e72ed41b5a…` | `cc13c9e72ed41b5a…` | lf |
| live r1 driver `scripts/run_d1_deepline_arm_20260928.py` | `2a1b91ea4d654174…` | `4592bcd9f139176d…` | **crlf** |
| shared `src/manipulation_lab/runtime.py` | `ce5b41ae77f04fd7…` | `ce5b41ae77f04fd7…` | lf — **unmodified by this task** |

The r1 row is the hazard made concrete: the same file, unchanged since Stage04, has two different
digests because its bytes carry CRLF while my files carry LF, and `core.autocrlf=true` with no
`.gitattributes` means a checkout can flip either one without touching an instruction. r2 therefore
binds its execution identity to the semantic digest and records the raw digest alongside. This
corroborates the independent PushT readiness finding in the same planning document.

## Unchanged scientific content

Rule v3 (`accept ≤ 0.31`, `boundary ≤ 0.38`, correlated second window 1751-2000 must also be `≤ 0.31`),
plateau threshold 0.40, window bounds 751-1000, dx gate (`moving_amplitude_ratio ≥ 0.25` and
`mae ≤ 0.75`, validation), home gate arithmetic (`with_home ≥ max(1, ceil(2·delivered/3))` and
`delivered ≥ 1`), 6 registered candidates per pool, 10000 updates, `max_seconds` 2700, uniform sampling,
`goal_position_v1`, dataset `datasets/m1_research_20260925_001`, home resets 880300-880303, both pools
required for confirmation. Tests pin these constants
(`AdoptedDispositionVocabularyTests::test_thresholds_and_windows_are_unchanged_by_the_separation`).

## Accepted CC-02 — correlated windows and one-dataset seed groups

1. The second window is a **correlated later window of the same learning trajectory**, never an
   independent replication. Recorded as `correlated_second_window_verdict` with
   `independent_replication: false` and `window_kind: later_window_of_the_same_learning_trajectory`.
2. Pools 1 and 2 are **disjoint optimizer-seed groups on one dataset**, not independent acquisition
   cohorts. Verified: all 12 frozen configs share the dataset, `sampling_mode=uniform` and the recipe,
   differing only by `seed`/`sampler_seed` (`sampler_seed = seed + 1` in all 12).
3. The home profile 880300-880303 is **reused development evaluation**, not blind independent
   confirmation, and every confirmation statement must disclose that.

## Accepted CC-03 — validity prerequisite, with arithmetic kept separate

1. Every registered candidate must hold a completed scientific disposition
   (`delivered` or `screened_discard`) for a pool to be scientifically interpretable. Unresolved
   technical attrition makes the pool `undetermined_technical_attrition`.
2. Delivered-only home arithmetic and `candidate_yield` (delivered ÷ 6 registered) are reported
   separately and never merged.
3. **Zero delivered produces no percentage and no positive verdict.** `share_of_delivered` is `None`;
   the branch is `no_delivery_after_complete_scientific_screening` when all six were screened and
   rejected by rule v3, and `undetermined_technical_attrition` when infrastructure prevented execution.
   Neither is written as "home capability disproven" for models that were never trained.
4. A single delivered, successful seed may satisfy the original arithmetic. It is reported with its
   denominator and its **Wilson 95 per cent interval** (`home_success_uncertainty`), and is labelled
   `tiny_denominator_disclosure`. For 1/1 the interval is `[0.2065, 1.0]` — wide enough that no reader
   can mistake it for population capability.
5. `confirmation_claimed` is always `false` on a single pool, and
   `registered_screen_scope_note` states that even both groups passing is the registered limited
   seed-group screen.

## Accepted CC-04 — separate flags, and dx stays non-gate

The original §3 explicitly labels dx and lifted as non-gate, so **no requirement that every dx
diagnostic pass was added**. The disposition now returns independent fields:

| Field | Meaning |
|---|---|
| `home_gate_arithmetic` | the registered arithmetic only: denominator, seeds with a home success, threshold, `met`, `share_of_delivered` |
| `candidate_accounting_complete` | all registered candidates hold a scientific disposition and every delivered candidate's home set is complete |
| `diagnostics_complete` | every delivered candidate's diagnostic exists, parses, is identity-matched, and covers exactly train/validation. Vacuously true when nothing was delivered |
| `overall_report_valid` | accounting complete **and** diagnostics complete |
| `dx_descriptive`, `lifted_descriptive` | counts only, each carrying `gate_is_non_gate: true` |
| `scientific_branch` | `gate_met` / `gate_not_met` / `no_delivery_after_complete_scientific_screening` / `undetermined_technical_attrition` |

Rules that follow from this separation, each with a test:

- A pending or unverified diagnostic **does not** invalidate the home disposition; it withholds the
  complete-report declaration only
  (`test_pending_diagnostics_do_not_invalidate_the_home_disposition`).
- A verified diagnostic reporting **FAIL** is a valid result and does not block the report
  (`test_a_verified_dx_fail_is_a_result_not_a_missing_output`).
- Computed thresholds were not moved to make any fixture pass, and `pending_analysis` is never treated
  as success.

## Accepted overclaim corrections

1. A pool whose screens fail is **negative or inconclusive within its stated scope**. The earlier
   framing "当前方法层级的天花板确认" (the method-tier ceiling is confirmed) after two negative pools is
   not retained: a failed screen on one dataset, one task and one recipe does not establish a ceiling
   for a method family. Historical reports are left as written; this addendum is where the corrected
   reading is recorded going forward.
2. **No third pool is auto-launched** after mixed results. Any new pool needs a fresh, justified,
   separately authorised design.
3. `Launch_D1_Pool1_R2.bat` starts pool 1 only; no launcher in this delivery dispatches pool 2
   (`DispatchIdentityTests::test_r2_launchers_never_dispatch_the_live_r1_driver`).

## Resource-ownership correction accepted from §68, with the platform check intact

`runtime.preflight` matches keywords across the **whole** command line, so an interpreter under
`.venv-train` makes an idle control driver look like a research worker. Evidence captured during this
task: the live r1 driver (pid 33268) appears in its own scan as `research=[17700, 33268, …]` while the
identical script run from a path without `train` (pid 33720) does not.

The accepted boundary is respected: **the shared check is not weakened and was not edited**
(`runtime.py` digest unchanged). r2 instead classifies who actually blocks it —
`gpu_compute_app`, `lab_worker_lock`, `worker_command`, `unreadable_process`, `project_stop_or_campaign_lock`
versus `interpreter_path_artifact` — using observable facts, and stops with
`blocked_by_control_plane_artifact_only` instead of paying a multi-hour wait for a bookkeeping artifact.
The proposed one-line precision change for the runtime owner is in
`RUNTIME_OWNER_PATCH_PROPOSAL.md`; it is **not applied here** because live runs are bound to the current
runtime bytes.

## Budget bindings accepted from §69

- Resource waiting is infrastructure status, never a scientific candidate failure, and never advances
  to the next candidate.
- Finite bounds only: `poll_seconds = 60`, `--resource-budget-seconds` default 21600 (6 h) per stage,
  explicit in every `pool_start` record.
- Waiting wall time, probe cost, avoided reload, spawn seconds, active compute and wall seconds are
  recorded in separate categories (`elapsed_categories`), with unknown durations named rather than
  inferred.
- The 19 recorded r1 attempts plus the one still in flight are preserved as historical engineering cost
  and bound as parent history in `REPLACEMENT_MAP.json`. They are not counted against r2's scientific
  budget, and they are not erased from project cost.

## Status

Adopted as the planning basis for r2 pool-1 execution. **GPU authorisation remains separate:** nothing
here starts pool 1, pool 2, any training, any evaluation, or any pause of the live r1 driver. The next
allowed action is a scoped user instruction for `Launch_D1_Pool1_R2.bat` after the runtime owner has
released pool 1 and the zero-outcome snapshot has been re-verified at takeover.
