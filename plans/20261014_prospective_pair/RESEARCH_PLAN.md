# Prospective same-state action-effect diagnostic

Status: **preparation only; native qualification passed on an inspected case; no contract frozen and no unseen-reset collection launched**.

This is the next L1 PushT mechanism diagnostic after the completed shared-penalty control and the web decision review `paired_state_decision_20261014_v2`. It is a feasibility and direction test, not a method-confirmation study. Stage-one publication work remains closed.

## Scientific question

On a genuinely unseen reset, at one state selected using only information available before the cut, can two frozen candidate action chunks produce a measurable and reproducible difference in short-horizon task progress? If so, does a visual input readout rank that difference as reliably as a privileged geometric diagnostic?

The competing explanations remain:

1. the frozen visual condition lacks information needed for action-effect discrimination;
2. the old action pairs are too sparse or poorly separated;
3. geometry supplies a privileged motion/contact/history cue omitted from the visual input;
4. the readout or target is mismatched to closed-loop control;
5. the effect is a small-sample or reset-specific development fluctuation.

The diagnostic must distinguish these explanations only within its registered scope. A positive privileged-versus-visual gap is not an information-theoretic bound and does not establish a deployable method.

## Frozen evidence and engineering qualification

- Prior archived paired-action material: 38 contexts, 76 branches, 32 training contexts and 6 inspected validation contexts.
- Strict-H6 derivative: 31 complete training contexts; the one H5/H6 context remains preserved and excluded from the strict derivative.
- Completed saved-data controls: actions-only OOF 13/22, visual OOF 13/22 after penalty matching, geometry OOF 15/22; historical validation 4/6, 4/6 and 5/6 respectively.
- Nine archived action-different pairs have identical object endpoints, so command separation alone is not an information guarantee.
- `reports/prospective_pair_20261014/NATIVE_ACCEPTANCE.json` records a PASS for the known-case qualification on NVIDIA CUDA:0 and NVIDIA OpenGL. It performed no unseen-reset collection, optimizer update, actor/encoder update or teacher query.
- The old 360.18-second replay cost is not a fresh-prefix cost. Fresh collection time and GPU cost remain UNKNOWN until a scoped native calibration is charged.

The qualification run and all earlier diagnostics are closed. They must not be relabeled as fresh evidence or resumed.

## Proposed population and strata

`CANDIDATE_SLOTS.json` is a candidate list only. It is not a frozen contract.

- Candidate reset namespace: 20330001–20330016.
- Recheck metadata conflicts, prior physical-state identity and split disjointness immediately before freezing.
- Sixteen slots are proposed: eight `near_rotation` and eight `early_motion`.
- Actor seeds alternate 6101 and 6102 within each stratum.
- If a reset collides with a registered prior pool or cannot be proven fresh, reject the slot before any policy query; do not silently replace it after seeing outcomes.

## Prospective cut rules

The prefix policy and all cut decisions use only information available at the current step and earlier.

At a positive replan boundary `step % 6 == 0`, with `0 < step <= 150` and yaw error greater than 5 degrees:

- `near_rotation`: choose the first boundary with object–target XY distance at most 30 mm.
- `early_motion`: choose the first boundary that is not `near_rotation` and whose preceding six executed controls have block XY path greater than 0.5 mm or wrapped yaw path greater than 0.5 degrees.

If a slot has no qualifying cut by step 150, record `unreachable_slot` with its complete prefix and retain it in the denominator. Do not switch strata, choose a later event, or replace the reset.

The motion threshold is a prospective heuristic, not a contact theorem. The step-end `Fixed_Jaw` flag is auxiliary metadata only; it does not cover inner simulation substeps or other robot bodies.

## Candidate actions and common state

At the selected cut, compare exactly two frozen proposals:

- `base`: the frozen actor's ordinary six-target action chunk;
- `residual`: the existing frozen local-policy-edit proposal generated from the archived patch bank and the same actor/head.

No teacher action query, optimizer update, actor update, encoder update, threshold tuning or proposal selection is allowed.

Before branching, save and audit the complete pre-action state:

- qpos, qvel, act, ctrl;
- mocap pose;
- solver warm-start state;
- simulation time;
- target position;
- wrapper step and task state;
- the two-frame camera observation;
- conditioning features and both normalized/physical proposals.

Both branches must begin from independent copies of the same complete state and the same observation. A branch fails preparation if the state, input or action provenance cannot be reconciled.

## Outcome definition

Use a bounded episode of at most six controls, with early termination on the registered simultaneous task success predicate. Do not pad an early-success branch to six controls.

The primary target is the terminal progress observed within this bounded branch. This is the only target currently defined for the draft pilot. The preserved 2026-10-13 archive cannot evaluate a second target that asks whether this short-horizon effect predicts the original full-episode terminal success: its branch units do not contain a post-branch continuation under the frozen base policy. If that question becomes necessary, it must be registered as a separate optional continuation variant, restoring the same cut state independently for each candidate, executing the bounded branch, then continuing each branch with the frozen base policy while preserving the full terminal trajectory. It is disabled in the current template and would require a separate explicit launch decision.

For every branch record:

- actual executed length;
- success and first-success step;
- terminal distance and yaw;
- progress value at the cut and at termination;
- per-step physical trajectory;
- applied action source and masks;
- camera-health receipts;
- sampled contact flags only as auxiliary observations.

The primary descriptive label is terminal progress change over the actually observed bounded episode. The old strict-H6 numbers must not be reused as if they had this target definition.

## Analysis split and stopping rules

The new slots are evaluation-only for this diagnostic. Any new visual/geometry/action-only readout must be fit and selected using only a separately declared old training derivative; the six already-inspected historical contexts cannot become an untouched test set. The fitting identity, target definition and regularization must be frozen before revealing new-slot labels.

Retain every slot, including unreachable and zero-effect pairs. Define an informative pair before reading the input-arm results as a non-tied terminal progress difference under the frozen tolerance. A minimum of eight informative independent slots is a feasibility threshold for interpreting a direction comparison, not a power guarantee. If fewer than eight informative slots are obtained, stop with `insufficient_action_information`; do not collect replacement slots.

Decision branches after the bounded diagnostic:

- privileged clearly better on informative unseen pairs: investigate observability, representation and omitted dynamics; do not call it an information bound;
- visual and privileged both rank effects: lower representation priority and investigate action target/closed-loop compatibility;
- both rank poorly or most pairs tie: stop this action-effect route and prioritize action coverage, horizon/target semantics or dynamics;
- insufficient reachable or informative slots: stop the pilot and retain UNKNOWN.

No branch authorizes a larger matrix, encoder training, world-model training, teacher querying or a new method claim.

## Authorization boundary

Current scope permits preparation, source inspection, contract auditing, native qualification and code/test work needed to make the bounded diagnostic reviewable. It does not authorize the unseen-reset collection itself. Launch requires a separate explicit user instruction bound to a frozen contract, resource estimate and current GPU admission.

The next local handoff is therefore:

1. audit candidate-slot disjointness and source identities;
2. finish the frozen-contract template and collection/audit entrypoints;
3. run affected CPU and native preparation checks only;
4. report the exact remaining cost and authorization boundary;
5. wait for explicit launch authorization before any 20330001–20330016 policy prefix or branch is executed.

## Cycle questions

Failure explanation changed: shared-penalty strength is weakened as the sole explanation; sparse action alternatives and train-to-reset generalization remain supported concerns; visual information sufficiency, dynamics omission and target compatibility remain unresolved.

Student behavior: no new student behavior has been established by the saved-data controls or the known-case native qualification.

Next budget: this pilot is worthwhile only if it produces enough genuine, informative same-state action contrasts to change the choice between representation, action-target and data-coverage routes. A low-information or mostly tied pilot is a valid stopping result.
