# D1 Revision Proposal — execution identity r2 (Stage04 C01b)

TASK_ID: L1-A00-C/C01 · Date: 2026-09-28 · Status: **proposal, nothing launched**
New files only. The live r1 driver, its decision log, all runs, checkpoints, gates and prior stage
artifacts are untouched.

## Why a new identity instead of editing r1

`scripts/run_d1_deepline_arm_20260928.py` (sha256 `4592bcd9f139176d…`) is the source of a run that
is executing right now (pids 33268 → 33720). Editing it would change the identity of the very
evidence this task is supposed to adjudicate, and the task sheet forbids replacing live source. So
r2 is a separate module plus a separate driver, and r1's history stays readable as it is.

r2 deliberately uses a **different execution suffix**: candidate runs land in
`runs/training/d1_pool1_seed881001_20260928_002` and results in
`reports/d1_deepline_20260928_r2/d1_pool1/`. The frozen `_001` **recipe inputs** (`configs/*.json`)
are reused unchanged — they are scientific inputs, not outputs. Nothing in r2 can overwrite an r1
artifact.

## What changed, mapped to the allowed repair list

| Allowed item (task sheet C01b) | r1 defect | r2 implementation | Proven by |
|---|---|---|---|
| deterministic exact config resolution + static existence/schema validation before reserving an attempt | `:113` composed paths inline; a missing config was discovered by the child traceback *after* the loop had moved on | `d1_execution.candidate_paths` is the single template source; `preflight_candidate` checks existence, TrainSpec schema, prereg recipe equality, seed binding, checkpoint grid, dataset presence and run-identity collision **before** any subprocess | `test_missing_config_is_refused_before_any_attempt`, `test_a_null_or_non_object_config_is_not_accepted_as_valid`, `test_schema_recipe_and_binding_violations_are_named`, `test_consumed_run_identity_is_refused` |
| correct diagnostic command/module invocation and write/read paths | `:157` writes into `{pool}/`, `:162` reads from the stage directory → gate permanently `pending_analysis`; the doubled `d1_` prefix still sits in the evaluation path `:154`/`:164` | one `candidate_paths` value feeds both the `--out` argument and `read_dx_gate`; `read_dx_gate` also pins schema, `status == complete`, partitions `{train, validation}`, and `identity.checkpoint` | `test_writer_and_reader_share_one_diagnostic_path`, `test_wrong_pool_or_run_diagnostics_cannot_satisfy_the_gate`, `test_a_diagnostic_at_the_r1_reader_path_is_ignored`, `test_foreign_checkpoint_is_refused_not_downgraded` |
| explicit subprocess return-code propagation | only `train`'s screening checked `returncode`; `evaluate`, `diagnostics`, the second window and the final resume results were stored and ignored; the 240-retry loop returned the last result silently | `stage_outcome` maps (returncode, stderr, artifact presence, pause semantics) to COMPLETE / PAUSED / TECHNICAL_EXIT / RESOURCE_BLOCKED and records `attempt_consumed`; `wait_for_resource_window` reports the budget honestly and stops the pool instead of advancing | `test_return_codes_propagate_explicitly`, `test_resource_block_consumes_no_attempt` |
| complete expected episode keys/counts, verdict and identity checks before success | `:166-167` counted any subdirectory with a parsable `episode.json`, defaulting to 0 when the directory was missing and crashing on `.pending-*` staging entries | `read_home_outcome` requires the manifest, verifies `digest(identity) == identity_hash`, `purpose`, `train_step`, checkpoint path, the four reset seeds, the exact expected index set with no extras, and runs the lab's own `runner.verify_episode` (which recomputes success and lifted from the raw trace); any shortfall raises `OutcomeIncomplete` | `test_missing_or_partial_episodes_are_never_zero_successes`, `test_pending_staging_directory_is_rejected`, `test_wrong_identity_fields_are_rejected`, `test_the_real_episode_verifier_is_used_by_default` |
| PID/create-time/run-bound ownership; malformed or unknown locks refuse safely | `:68-82` `clear_stale_lock()` parsed only `pid`, treated a malformed or keyless lock as pid −1 and **unlinked it**, and used a PowerShell existence probe that raises on a live PID and cannot detect PID reuse | `probe_owner_state` returns `absent` only when the PID no longer exists, `alive` only on a matching creation time, and refuses when the number exists with a different creation time; `reclaim_worker_lock` archives (never deletes) and only for the run about to start — the same rule as the existing `runtime.archive_dead_worker_lock` | `test_malformed_lock_is_never_deleted`, `test_live_owner_is_refused`, `test_reused_or_damaged_pid_is_not_treated_as_stale`, `test_lock_from_another_run_is_refused`, `test_dead_matching_owner_lock_is_archived_not_deleted`, `test_lock_rewritten_during_recovery_aborts_the_reclaim` |
| reviewed scientific predicate held unchanged | — | rule v3 thresholds, both window definitions, the dx gate and the `home ≥ 1` / `≥ 2/3` arithmetic are imported from `adjudication.py` and re-expressed identically (`max(1, ceil(2*len(delivered)/3))`) | `test_rule_v3_boundaries`, `test_primary_gate_threshold_arithmetic`, `test_gate_values_come_from_the_shared_dx_predicate` |

Additional r2 behaviour that r1 lacked, because the preregistration already promised it (CC-05):
`COST_LEDGER.json` per pool, `POOL_DISPOSITION.json`, time-stamped log entries carrying the driver
and preregistration hashes, refusal to overwrite an existing revision group without `--resume`,
`--resume` rejecting a foreign driver identity, per-episode `lifted` collection, and idempotent
reuse of an already-complete evaluation or diagnostic instead of re-invoking a writer that refuses
collisions.

The loss-window fix matters even though no window has been computed yet: r1's
`[{"step": i, ...} for i, v in enumerate(...)]` discarded the real step values, which disables
`plateau_window_mean`'s own missing/duplicate/extra guards. r2 passes raw rows through.
`test_the_r1_renumbering_would_have_hidden_a_damaged_trace` demonstrates a concrete trace shape
where r1 returns a mean and the true-step path raises.

## What r2 does NOT change

- The scientific question, the thresholds, the window bounds, the pool/seed registration, the
  dataset, the home reset set, or the two-pool confirmation rule.
- GPU serialisation. r2 keeps the existing `preflight`; it does not weaken the exclusive-render
  check, does not add a bypass, and does not raise any budget to push a blocked stage through.
- Any historical record. r1's `DECISION_LOG.json` stays as the evidence of what happened.
- `plans/LATEST.md` and the other stage index files, which the live run's owner maintains.

## The two questions this task cannot answer (they need the planner and the user)

1. **Is a restarted pool a technical replacement or a new scientific experiment?**
   The honest answer from the evidence: for the 18 path-defect attempts nothing at all was
   executed — no weights, no evaluation, no observation — so finishing the registered protocol on
   the same registered seeds is a **technical replacement**, not a new experiment. But
   candidate 881001 has since also lost an attempt to contention, and any pool restarted under r2
   would interleave two defect classes. If the planner wants the confirmation claim to rest on a
   single clean execution identity, the defensible move is to treat the **r2 pool as the first
   valid D1 pool** and keep r1's four launches as engineering history only. That is a protocol
   decision, recorded in `AUTHORIZATION_REQUIREMENTS.json`, not made here.
2. **How are the failed attempts and their cost counted?**
   r1 recorded none of them as cost. Measured here: 19 logged attempts plus one in progress, 0
   trained policies, and roughly 3 hours of wall clock for the single blocked candidate at
   16:43:21 → 19:51, spent mostly on dataset re-verification and CUDA availability probes inside a
   30-second sleep loop. Whether that counts against D1's budget, against the contending track, or
   outside the experiment's cost entirely is the planner's call.

## Open protocol items handed back

CC-02 ("independent" wording versus a second window of one trajectory), CC-03 (may an attrited pool
claim a gate at all), CC-04 (is the dx clause required for confirmation), CC-08 (cost text versus
the retry budget) are in `CONTRACT_CONFLICTS.json`. r2 reports both the preregistered arithmetic and
a `verdict_valid` flag with `scientific_branch=undetermined_technical_attrition`, which is the
conservative branch; adopting that branch as *the* protocol is a planner decision.

## Explicit non-actions

No pool 2 start. No replacement-candidate launch. No relaunch of pool 1. No new BAT file created.
No STOP marker written or removed. No lock deleted. No process signalled. r2 is present, tested and
**not run** — its existence is not authorization, and no PASS marker here means execution happened.
