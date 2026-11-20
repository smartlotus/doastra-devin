# Two-state frozen-teacher reachability proposal

Status: **CODE PREPARED; 27 CPU CHECKS PASSED; NOT AUTHORIZED OR LAUNCHED**. See `OPERATOR_GUIDE.md` and `reports/control_transfer_teacher_reachability_20261015/PREPARATION_VERIFICATION.json` for actual coverage and remaining NVIDIA checks.

## Question

Can the existing frozen DDPM100 teacher complete recovery from either of two fixed Control-induced failure states, under the original task and remaining absolute horizon? This checks whether the current expert supplies feasible recovery supervision for these cases before spending on another student-learning intervention.

The prior two-point intervention produced four successful supervised Candidate continuations, but the completed transfer screen observed no rescues among five and four Control failures. Neither fact establishes generalization. The two proposed cases were chosen after observing the old outcomes: this is a development diagnostic, not a representative sample or independent confirmation.

## Fixed cases and saved controls

| Case key | Absolute cut | Remaining controls | Maximum H6 queries | Observed failure |
|---|---:|---:|---:|---|
| `6101\|recovery\|2161015004` |360|640|107|Both old arms fail; translation occurs without completing orientation recovery; Candidate later deteriorates.|
| `6102\|recovery\|2161015008` |300|700|117|Both old arms fail; block position remains static in their common saved trajectories.|

No replacement cases, root resampling, new student endpoints or repeated Control/Candidate rollouts. Use the existing trajectories as descriptive saved comparators. The only proposed newly executed arm is the frozen teacher.

`SAVED_INPUT_BINDING.json` binds both source/cut/Candidate receipts and NPZ files, the sealed source pool, source contract and qualified native helpers. It verifies complete native byte checksums, genuine two-frame saved inputs and exact paired physical entry. Each native byte payload is17,515,456bytes. The preparation performs no model or simulator call. The actual restored current frame must still be rerendered and checked before the first authorized teacher query; saved pixels cannot replace a failed live check.

## Proposed scientific scope

- Existing teacher checkpoint/resources from `G05_PROTOCOL.json`, verified by actual hashes; DDPM scheduler,100 inference timesteps, two observations, raw16 physical float32 XY targets, H6 slice `[1:7]`.
- Sampling seed proposed as the existing SHA256 rule over teacher-weights SHA, root ID, original cut and absolute query step; first eight bytes little endian modulo `(2**31-1)`. Record all actual seeds and raw outputs. One stream per case; no outcome-driven rerolls.
- Original success: distance ≤0.015m **and** yaw error ≤5degrees at the same step. Stop at first joint success or absolute1000. Transient worsening is permitted and logged.
- At most1340 newly executed controls and224 new teacher sampling calls if both complete without success; zero optimizer updates and zero new root IDs. NVIDIA CUDA:0 and NVIDIA OpenGL only.
- Do not infer wall time from the previous FTE screen. The prepared contract proposes2700 cumulative worker seconds,6 attempted native restores and12 attempted backend constructions, with zero reset calls. All attempted physical replay stays inside1340 controls; queries stay inside224. A clean pause excludes waiting time. An interrupted open session conservatively charges the wall gap on reentry and may exhaust the budget. Time is checked at safe boundaries, so the admitted query/H6 block and persistence may finish beyond the time boundary. These are proposed limits, not an elapsed-time prediction or authorization.

## Implemented execution and remaining runtime checks

The separate `research/control_transfer_teacher/` controller reuses qualified `native_entry.from_arrays/restore` and the established teacher server/seed semantics, through the existing project dispatcher and monitor. The old `student636_teacher.py` controller remains fixed to its historical states; only its resource reader is reused. Six named BAT controls are prepared.

The ledger counts attempted backend construction, restore, physical controls and sampling before work. Query receipts bind full native byte hash, integration, pixels, joints, seed and raw output. Unknown output refuses resampling. Each nonterminal H6 end writes one of two alternating complete native checkpoints. A partial physical chunk can replay its exact cached query at most once, with attempted controls charged; remaining allowance must fit the next block before another query. Exhaustion leaves a technical incomplete case, never a scientific failure. No new global state manager is introduced.

The27 passing CPU checks comprise18 new controller/query/recovery fixtures and9 reused native-codec fixtures. Actual canonical prepare/check/monitor entrypoints passed; launch without an instruction and worker without a frozen contract refused before run creation. CPU checks cannot establish new-case rerender parity, teacher reachability, fresh CUDA sampling or whole-process NVIDIA STOP/resume; those checks remain unexecuted. Existing actual native qualification and dispatcher evidence are reused only within their unchanged coverage. Source closure268 files is archived with byte verification.

## Results and decisions

| Observation | Warranted decision | Remaining uncertainty |
|---|---|---|
| Both teacher cases succeed | Prepare a separately authorized, matched-budget correction-source/coverage learning ablation. | Whether students learn it, transfer, retention and novelty. |
| Only one succeeds | Restrict positive feasibility evidence to that case/class; retain the other failure. | No population recovery-rate estimate. |
| Both fail under the fixed stream | Do not assume this teacher can supply full recovery supervision here; compare a changed expert/planner/control scope or stop this version. | Other streams and physical reachability remain unknown. |
| Restore, observation, scheduler or action identity fails | Technical incomplete case; preserve evidence and diagnose. | No scientific teacher-failure conclusion. |

The strongest objection is that teacher feasibility may not translate into learnable or transferable supervision. If subsequent strictly matched student learning still does not improve new cases despite reliable teacher recovery, reassess the data-coverage priority and consider representation/control constraints or stopping this student recipe. No automatic downstream training follows this diagnostic.

## Authorization

The completed transfer contract is closed and has `automatic_downstream: false`. Its prior launch authorization and unused control allowance do not cover this new experiment. Prepare the reviewable execution package first; then obtain an explicit instruction for its final frozen scope. This proposal and the external review confer no launch authority.
