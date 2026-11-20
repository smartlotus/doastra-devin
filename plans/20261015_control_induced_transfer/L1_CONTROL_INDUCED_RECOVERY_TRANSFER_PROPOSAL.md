# Frozen-control conditional recovery transfer screen

Status: MAIN SCREEN IMPLEMENTED AND PREPARED, NOT LAUNCHED. The separate
old-state native qualification is COMPLETE. Prospective IDs are reserved in
TRANSFER_CONTRACT_DRAFT.json; no new root has been materialized or evaluated.

## Question and interpretation

The completed two-point Student636 intervention learned both supervised states
at both optimizer seeds. The next question is whether that behavior transfers
to additional states naturally visited by the frozen matched controls.
This proposed Level B study evaluates a conditional Control-induced distribution.
It does not certify global historical disjointness or the Candidate's autonomous
success from reset. No training updates, teacher actions, new labels, seeds,
endpoint selection or adaptive correction dose are included.

The exact web strategy is archived in
webhelp/chatgpt_review/student636_forward_action_decision_20261015_v2/.
This proposal adopts its ordering and screening purpose, with the local
scope clarifications below. None of its numerical values is an approved budget.

## Frozen endpoints and allocation

Use only control_6101, candidate_6101, control_6102, candidate_6102 from the
completed audited cycle. Bind exact checkpoint, normalization, native simulator,
renderer, task and observation identities before any root allocation.

Precommit two nonoverlapping root sequences: at most24 recovery root IDs and
12 finishing-sentinel root IDs. The new draft reserves2161015000--2161015023
and2161015024--2161015035, respectively. Neither sequence has been executed.
Both Controls share each sequence; within each seed take at most one state
per root. Exclude the explicitly bound known development seeds and physical initial
states. This finite exclusion is not an exhaustive historical-use registry;
global historical physical and teacher-pretraining disjointness remain UNKNOWN. Do not select or replace roots using Candidate
outputs. Invalid roots and missing triggers consume the precommitted allocation;
no unplanned refill. Record every attempted root and its disposition.

Seal both source pools and all cut/Control-outcome receipts before opening
Candidate evaluation. Source Control suffixes supply the matched Control
outcomes without rerunning them. Preserve every Control success, including
success after a recovery trigger; do not select only eventual failures.

## Recovery selection, fixed before new outcomes

At the first H6 decision boundary satisfying all of the following:

- absolute control step300 through900 inclusive;
- distance15 through35mm inclusive and yaw error strictly above5 degrees;
- net block XY displacement over the preceding12 controls at most0.2mm;
- original simultaneous15mm/5degree task criterion not attained.

Preserve the entire recent block path as well. Small net displacement can
include returning motion; the rule is not proof of physical immobility.
No feature-distance, Candidate score or hindsight search selects the cut.
The constants have development motivation, not an independently optimized
trigger guarantee. Do not tune them on the new root pool.

Target12 qualified states per seed. Resume the paired Candidate from the exact
cut to first success or absolute step1000; the horizon is never reset at the cut.
Record both wins and Control-only successes, full trajectories, queries and
trigger incidence. Two seeds share source roots; do not pool them as24
independent environments.

## Separate finishing sentinel

Use the separate12-root sequence. Select the first H6 boundary at step300-900
with distance at most35mm, yaw above5degrees and no prior task success.
There is no small-motion condition. Admission to the sentinel additionally
requires that the source Control subsequently satisfies the original complete
task criterion by1000. Select the first8 eligible Control-success states per
seed before any Candidate outcome is opened.

This explicitly defined joint-goal finishing distribution is a functional
regression sentinel. Its equivalence to all historical old-coupled skills is
NOT established. Do not label an arbitrary step870 as a semantic skill or reuse
the trained/development retention870 state as an independent observation.
If this proposed stage cannot be qualified, preserve an incomplete sentinel
result and do not make an overall preservation claim.

Any Candidate failure on an admitted Control-success sentinel is a damage
signal and prevents escalation. Zero losses on8 states is weak negative
evidence: a pointwise one-sided95% upper damage bound is about31.2%, not proof
of noninferiority or absence of forgetting.

## Predeclared screening decision

Define W=Candidate-only success and L=Control-only success. Keep optimizer
seeds separate. With12 valid recovery pairs per seed and8 valid sentinels per
seed, require W-L at least4 and L at most1 for BOTH seeds, and no sentinel loss.
This is a development-to-transfer screening signal, not formal population
significance. Report the complete paired tables and uncertainty.

With zero rescues at both seeds, report that observation and the pointwise
zero-count bounds (about22.1% at N12 under the stated sampling assumptions).
Do not pool seeds, promise simultaneous intervals or declare the method family
ineffective. Below-quota pools are insufficient opportunities, not policy
failure. Motion without full task recovery remains a secondary observation.
All other complete outcomes leave conditional transfer unestablished for this
fixed recipe. No extra seeds, updates or trigger changes follow automatically.

## Bounded work and the critical implementation constraint

The proposed nominal maximum is exactly100000 controls:

| Work | Maximum controls |
|---|---:|
| Two Controls x24 recovery roots x1000 | 48000 |
| Two Candidates x12 admitted cuts x700 | 16800 |
| Two Controls x12 sentinel roots x1000 | 24000 |
| Two Candidates x8 admitted cuts x700 | 11200 |

This bound requires exact direct native restoration and reuse of the source
Control suffixes. Replaying prefixes for each arm would exceed this geometry.
No retries are free: every extra control consumes the same proposed100000 cap,
and the run may therefore terminate incomplete after a retry. Budget ledger
and state IDs must distinguish36 unique roots, actual reset calls and native
restorations. The implemented geometry uses at most72 actual reset calls (36 roots shared
by two Controls), zero Control-start restorations and40 Candidate-cut
restorations. The encoder helper constructs a native environment but performs
no reset or simulation step. Queries are capped at16800 and each unfinished
unit has at most two attempts; all retries consume the same work caps.

The separately authorized old-state native qualification completed under its
own2000-control/4-reset/12-restore/32-query contract. Actual costs were1602
controls,2 resets,8 restores and8 new student queries,77.093 seconds. It used
zero new roots, teacher queries or optimizer updates. These costs do not buy
allowance in the main screen. Archived native bytes, arrays and source hashes
passed an independent CPU saved-evidence audit. Live continuation parity was
observed by the technical worker using exact cached predictions; independent
fresh-inference determinism and process-level STOP/resume were not tested.
Elapsed time is advisory; scientific work caps and manual STOP remain binding.

## Native entry and execution requirements

Reuse the existing native snapshot/integration and GPU lifecycle components,
with no edits to frozen historical runs. Native state, model body parameters,
wrapper absolute step, random streams and action-queue position must match.
At H6 boundaries the pending action queue is empty. The current rollout appends
an observation after EVERY control, so its two-frame input is the actual
immediate previous/current observations, not two replan-spaced frames.
Preserve the genuine previous frame; rerender and verify the current frame
instead of substituting a convenient bank image. Match both cameras and joints
at the branch entry, then update observations normally during continuation.

Source and Candidate branches must use NVIDIA RTX5060Laptop CUDA:0 and NVIDIA
OpenGL. The new worker must preserve existing owner/dispatcher identities,
STOP and committed-unit recovery. Every attempt and incomplete control/forward
is charged; unknown in-flight work must not be silently repeated. Add exact
source/cut/endpoint/input receipts, lane provenance and independent raw audit.
Use the existing readonly TUI and named manual controls only after this full
path is actually implemented and validated.

## Implemented program and verification limits

research/control_induced_transfer/ contains the bounded source-pool worker,
immutable sealed selection, Candidate continuation, independent saved-array
audit, query cache/attempt ledger, full native cut codec, exact-run controller
and read-only TUI. Six named Chinese BATs route through the canonical
scripts/run.ps1. Thirty CPU tests cover selection, preserved Control successes,
underfilled pools, sealed-data drift, skipping committed units, STOP before new
work, unknown forward refusal, immutable commits and native persistence.
They do not establish the full main campaign on new roots.

The actual NVIDIA technical test proves the persisted previous/current input
and12-control continuation matches the accepted live-copy branch at two known
state types and all four matched endpoints. Current initial-success handling
and optional camera receipts extend that loop without changing the qualified
unsuccessful-entry action path. The full main source collection, end-to-end
process STOP/resume, and all new-root policy outcomes remain unexecuted.
The preparation contract is not a scientific result or an authorization.

## Decision after the screen

A positive conditional signal warrants a separately designed paired full-reset
comparison and a correction-dose/data-mixture ablation before a method claim.
The new roots may then be development data, not an independent confirmation
pool reused for tuning. A no-rescue result despite known-point learning would
weaken transfer of this fixed two-point intervention; it would not uniquely
identify frozen representation, contact information or coverage as the cause.
A finishing loss blocks escalation; an underfilled trigger pool calls for an
incidence/selection assessment, not more seeds or changed thresholds in place.
The present intervention uses established corrective-supervision ingredients;
algorithmic novelty remains unestablished. No new architecture or experiment
budget is selected automatically from these possible outcomes.
