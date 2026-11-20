# A bounded privileged-reference feasibility check at two saved native cuts

Status: **STATIC INPUT/INTERFACE/COST PREPARATION ONLY; NOT EXECUTABLE OR AUTHORIZED**.

## Question and motivation

Can the existing privileged primitive-shooting controller produce an actually executed recovery witness from either of the two fixed Control-induced failure states, under the original task and remaining horizon? The frozen DDPM100 teacher completed both continuations without success. Historical known-state teacher recovery and subsequent student learning remain valid, but they do not establish a reference recovery trajectory at these new states.

This is a reference feasibility diagnostic. The privileged planner is established project code, not a new learning method, and its success would not establish student learning, transfer or novelty. Failure of a finite primitive search would not prove physical impossibility. The stage-one TMLR manuscript remains a separate completed technical preparation package.

## Fixed scope

| Case | Absolute cut | Maximum live continuation | Saved controls |
|---|---:|---:|---|
|`6101\|recovery\|2161015004`|360|640 actions|Existing Control, Candidate and DDPM100 teacher|
|`6102\|recovery\|2161015008`|300|700 actions|Existing Control, Candidate and DDPM100 teacher|

Keep the exact complete native payload, model-body goal and genuine two-frame entry inputs. No reset calls or new root IDs; no student forward/training or DDPM100 queries. The success criterion remains first simultaneous distance≤0.015m and yaw error≤5degrees, no later than absolute1000. Do not combine separate geometric minima or substitute the planner's weighted ranking cost for success.

## Interface qualification before search

The existing `ExpertWorld` constructor/collection flow creates/resets its own world and cannot serve as this continuation. Prepare an isolated adapter around the qualified real backend/model with a separate full native trial copy. Preserve the old expert and old contracts.

For each state, compare one fixed six-action trial with the corresponding previously executed Control action slice `[cut:cut+6]` and its saved complete integration/physical trace. This proposes12 new trial controls and no repeated live-Control rollout. Initial real native restore/rerender must match the source input before any trial. Check that trial work leaves the live complete state, body goal, wrapper/RNG and current input unchanged. A mismatch is a technical invalidity; do not search or loosen tolerances to make it pass. The actual comparison tolerance and full readback checks must be fixed in the executable contract before authorization.

This archived-reference qualification does not certify all future trial/live predictions. Log and check the selected primitive's trial prediction against its actual live execution during the diagnostic. Full MjData copy is the starting design: the old integration-only trial restore plus `mj_forward` cannot be assumed equivalent to the qualified native state.

## Existing algorithm and new bounded execution

Retain the existing `push-primitive-v2-f32` geometry, objective, action box,12mm interpolation and deterministic candidate ranking/subset. Use48 candidates and at most25 planning sweeps per case. Proposed primitive seed is the original root ID plus `primitive_index*100003`, matching the existing collection convention. Cache the fixed candidate order, paths, completed predictions and selection; do not reroll candidates after an unfavorable result or interruption.

Absolute live horizon replaces the collection default500-action limit explicitly. The original stable-hold training quality gate is not modified or automatically passed. No training dataset is admitted by this feasibility run. Its first joint success, if any, is a reference witness only.

The25-sweep bound can be exhausted before absolute1000. Such a case is incomplete under the planning cap, not a complete-horizon scientific failure. A full unsuccessful continuation is reported only if it actually reaches1000 with valid identity and original criteria. Time, trial or restore exhaustion likewise preserves a censored/incomplete outcome.

## Cost evidence and proposed limits

The static enumeration uses saved physical arrays and existing pure geometry functions, with no model/world, planner call or physics. It reconstructs the first48 candidate paths as1149 and1207 trial-control equivalents. Signed yaw is−113.259degrees for the first state and+37.017degrees for the second; absolute yaw cannot replace orientation in the planner.

The configured action box and shortest-route code bound a path by11 segments of39 interpolated actions, at most429 controls. A full default two-case25×48 sweep has a theoretical ceiling of1,029,600 trial controls. This is neither a measured workload nor a recommended allocation. The XML/default timestep implies50 MuJoCo substeps per control; future actual model readback must confirm it before using these caps.

Proposed resource ceilings, subject to implementation/static validation before a launch request:

| Resource | Per case | Total |
|---|---:|---:|
|Live control attempts|640 /700|1340|
|Qualification trial controls|6|12|
|Main-search charged trial controls|40000|80000|
|All charged trial controls|40006|80012|
|Trial substep reservations at50/advance|2000300|4000600|
|Live substep reservations at50/advance|32000 /35000|67000|
|Planning sweeps|25|50|
|Candidate trial attempts|1200|2400|
|Trial restores/copies, including qualification|1201|2402|
|Live native restores, including resume|Bound in final controller|6|
|Backend constructions, including resume|Bound in final controller|6|
|Cumulative worker seconds|900; no completion estimate|1800|

40000 main-search trial controls per case is a proposed computational ceiling informed by the initial-sweep sizes and existing25-sweep configuration. Later states may have different path lengths, so this allocation does not guarantee all sweeps or the full horizon. Actual throughput, CPU/GPU cost and success remain UNKNOWN. No resource is borrowed from the closed teacher contract.

Use NVIDIA CUDA:0 identity and NVIDIA OpenGL for the real backend/rendering; trial dynamics are CPU MuJoCo physics and must be counted as such. Do not label them GPU model inference. New policy queries/optimizer updates remain zero.

## Counting, pause and recovery requirements

Charge candidate trials, full planned path controls/substeps and copies before trial physics, then separately record completed controls/substeps and any unknown interrupted remainder. A batch reservation is a charged upper bound, not evidence that every reserved action was executed. This avoids a disk transaction on every internal MuJoCo step while keeping conservative hard work caps. Never silently refund unknown work or report reserved counts as actual completed physics.

Pause must preserve the current live native state, genuine history, primitive/candidate cursors, fixed paths, completed candidate scores and any selected pending live path. An incomplete deterministic trial may replay its same cached path at most once, consuming the original allowance; an interrupted candidate is not a failed candidate. A live path cannot be discarded and replanned for free after resume. The old H6 empty-queue checkpoint precondition is insufficient for variable-length primitive paths; the new wrapper must explicitly preserve queued actions and support its declared safe boundaries. CPU fixtures and a read-only TUI/BAT entry are required before requesting launch. Do not claim fresh NVIDIA pause/resume acceptance from fixtures.

## Outcome-to-decision branches

- **One or two witnessed recoveries:** reference feasibility is established only for the successful case(s). Consider a separately prepared matched-source/dose student-learning study; no automatic training, demonstration qualification or novelty claim.
- **Full valid horizon with no recovery:** this fixed finite controller did not recover that case. Retain the negative result and reassess prevention/control scope; do not infer all controllers fail or tune and rerun silently.
- **Planning/trial/time/restore cap before a full outcome:** incomplete/censored. Report actual and reserved work, current geometry and the missing endpoint separately.
- **Identity, native/input or trial/live parity failure:** technical invalidity. Preserve evidence and stop before interpreting recoverability.

The strongest objection remains that a successful state-privileged planner may produce behavior the fixed visual student cannot learn or generalize. A future learning intervention must independently match supervision dose, updates, seeds and old-skill data, and evaluate autonomous behavior on an unopened state pool.

## Current deliverables and missing work

Complete: the source-only compatibility audit, source/input fingerprints, closed DDPM100 result, official-source review and pure-array first-sweep/worst-case cost enumeration. Not complete: a native-cut expert adapter, counted search controller, exact pause/restore semantics, executable source-bound contract, tests and six operator controls. No new run exists. Finish that preparation before asking for a specific new launch instruction; do not ask for approval of this non-executable draft.
