# L1 confirmation source-gap disposition — 2026-10-15

## Decision

Keep the independent-confirmation direction. Close the historical source scan and move to a bounded, forward-looking qualification review. Do not freeze a confirmation contract or launch a new reset pool yet.

The Student636 targeted-correction result remains a positive development signal. It is not independent generalization evidence.

## Evidence already sufficient for exclusion

- `L1_20261012_RESULT_HISTORY_SCAN_20261015.json` records 105 distinct reset identities observed in 15 result-bearing 20261012 L1 runs. They include paper-prior/sampler evaluations and recovery/development diagnostics.
- `CURRENT_L1_RESET_USAGE_LEDGER_20261015.json` excludes the known Student636 and retention identities:
  - `20300005`: training, development, opened evaluation and attempted.
  - `20292018`: development/opened evaluation/attempted.
  - `20300014`: historical development/opened evaluation/attempted; evaluation source manifest missing.
  - `20292005`: historical development/opened evaluation/attempted; evaluation source manifest missing.
- Every identity observed in the 105-ID result scan remains ineligible for a future independent pool until its provenance is semantically closed.
- `20340001–20340020` are only a candidate probe mentioned in audit material. They are not reserved, not qualified, and not evidence of freshness.

## Run-level provenance that is closed enough for historical exclusion

For `recovery_learning_20261012`, `initial_block_20261012`, `angular_supervision_20261012`, and `banked_rotation_20261012`:

- Parent `PIPELINE_STATE.result_sha256` matches the actual `RESULT.json` hash.
- Parent `RUNTIME_SOURCE_IDENTITY.json` records the code/input source identities.
- The evaluation subdirectories do not have independent `MANIFEST.json` files.

This is sufficient to bind the historical result to its run and code provenance for exclusion. It does not certify the complete reset-to-physical-state mapping, every failed attempt, or a fresh future pool.

## Remaining source gaps

The next read-only qualification review should target only evidence that can change future-pool eligibility:

1. Upstream demonstration/cache manifests and the reset/state sources used for training and model selection.
2. Actual run/attempt ledgers, including failed, cancelled and externally archived attempts.
3. The reset allocation rule, task/simulator version, random mapping and physical initial-state identity for any future candidate pool.
4. A separate old-coupled retention pool with a predeclared damage rule.

If a source cannot be recovered, record its coverage boundary and keep the affected eligibility `UNKNOWN`. Do not compensate with larger regex scans or a larger integer range.

## Qualification conditions for a future pool

A candidate pool can be considered for a new contract only after it has:

- no overlap with training, development, model selection or opened historical evaluations;
- a traceable task and simulator version plus reset-to-initial-state mapping;
- frozen Candidate and matched Control checkpoints and input identities;
- a separate old-skill retention pool;
- predeclared paired estimand, minimum meaningful effect, precision/power basis, resource cap and stop rules;
- explicit new authorization for any state reconstruction, reset, rollout or qualification run.

## Stop rules

- Any overlap or unresolved identity conflict excludes the candidate state.
- Missing authoritative allocation/state evidence keeps eligibility `UNKNOWN`.
- A future failure to show candidate net benefit closes the fixed two-point generalization claim; do not add updates or seeds after seeing the outcome.
- A future candidate-only gain accompanied by unacceptable old-skill loss is a trade-off, not an overall improvement.

No reset, simulation, forward pass, training, teacher query, paper edit or publication was performed for this disposition.
