# Sampling validation delivery

## Status

**S0–S3 complete. S4 is resource-blocked at draft readiness; P4/S5–S7 not run.** The motion-sampling implementation and its targeted CPU/logical checks are present in `extensions/manipulation_lab`. The intended two-arm effect is still unknown.

## Delivered

- Episode-keyed and correctly aggregated phase/action-axis tables, with source hashes.
- A train-only subset/candidate manifest for episode `078b9f6ad66e1d92a7bc` (seed 830005, 88 action frames, 17 motion candidate starts; status `prepared_not_run`).
- Backward-compatible uniform sampling and opt-in motion-balanced sampling with a separate sampler RNG, strict subset/source/candidate contracts, checkpoint resume state, per-update sample trace, and evaluation that avoids opening test arrays for subset experiments.
- `PLAN_OPTIMIZATION.md` and revised `NEXT_STAGE_PLAN.md` documenting stage status, seed status, and the resource gate.
- Immutable `EXPERIMENT_SPEC.json` draft records the proposed arms and data identities without claiming resource clearance, seed audit, frozen initialization, or a launched run.
- The draft JSON was parsed and its bundle, normalization-statistics, subset-manifest, and candidate-map hashes were checked against the current branch artifacts; all matched, and the resource-blocked/no-launch fields were verified.
- Exact test history and final targeted commands in `TEST_EVIDENCE.md`.

## Validation boundaries

- S3 passes the targeted sampler suite (8/8), operator suite (14/14), and one isolated four-update CPU checkpoint/resume fixture (1/1). The real subset manifest also reverified against its bundle and action array. See `TEST_EVIDENCE.md` for exact commands, hashes, and durations.
- No P4 training arm, model comparison, closed-loop evaluation, GPU run, or renderer run occurred in this delivery.
- The user reported that N9 is idle and memory is free. That status was not independently checked. In accordance with the established N9 boundary and plan section 8, no N9 state/STOP/lock/process data was inspected and no shared-resource arm was launched.
- The proposed P4 seeds (85201 model, 85202 sampler, 85203 arm order) remain unfrozen until the required resource gate and seed audit are complete. Seeds 85101/85102 were consumed by the short CPU recovery fixture and are excluded from P4.
- No evidence here shows improved sampling efficacy, student learning, closed-loop grasp success, spatial generalization, or research novelty.

## Re-entry

Continue at S4 in `plans/20260923_sampling_validation/NEXT_STAGE_PLAN.md`. First obtain explicit allowance for the plan's narrowly scoped read-only resource check and a confirmed idle resource window, or a verified resource-manager lease; do not read/write or control N9 without that allowance. Then audit candidate seeds and write a new frozen spec (preserving the immutable draft) before the first P4 optimizer update. Execute the two arms serially under the unchanged budget and compare them only on the plan's fixed natural-distribution evaluation set.
