# Stage03 — PushT Authorized Execution and Frozen Analysis

TASK_ID:L1-P01/P02. Dependencies:Stage02 accepted run disposition, implemented verified entrypoints, and an applicable explicit execution instruction.
Goal: answer the chosen frozen C/T question using complete, trustworthy evidence.

## Mandatory working contract

Work only under C:/Users/28389/Desktop/doastraforgpt. Read AGENTS.md and the task-relevant project rules first. Do not access doastra; explicitly designated LeRobot dependencies are read-only.
Read 00_START_HERE.md together with this task. Inspect current file changes, run identities and processes before touching executable dependencies. Preserve other Agents' work and all historical runs, checkpoints, gates and reports.

This task sheet specifies work when assigned; its presence grants no new rollout, training, collection, pause/resume or publication authorization. Complete authorized development and CPU checks without ceremonial stops. Real execution uses the concrete instruction already applicable to its exact scope; never infer it from a PASS marker.
Do not stop another Agent's worker or clear a lock/STOP to make this task easier. If active code prevents editing, prepare an isolated project-local patch/new module and give the runtime owner a precise maintenance handoff.

All research artifacts and publication-facing text are English. User explanations may be Chinese.
Use existing state/control/identity infrastructure; do not introduce another coordinator state store.
Write dated or digest-bound new outputs, refuse accidental overwrite, record source hashes and distinguish observation from inference.
Default one owner per file. GPU/render jobs stay serial; unrelated CPU jobs may coexist.

## Select exactly one branch

KEEP: finish only the missing eligible cells of the accepted original V1 experiment.
NEW: use a separately approved corrected protocol with new run identity and the agreed checkpoint rule. Retrain all affected C/T arms from the declared initialization; no corrected-T versus defective-C comparison.
Do not combine V1, V2 or later results into one nominal matrix. Retain failed/retired costs and seen-data declarations separately.

## Freeze checklist before launch

Read actual protocol, not this plan's shorthand:
training IDs/stats/checkpoints/processors/source dependencies;
C/T transform, RNG/sampler and optimizer recipe;
checkpoint selection; condition definitions;
optimizer seeds and three evaluation windows;
success/eligibility predicate;
authorized action, exact run, time cap and technical retry limit.

For accepted original V1:
C/T x4401/4402/4403,5000 updates, scientific checkpoint step005000;
home and four joint20mm directions;
100 attempted resets/cell,30cells/3000episodes;
windows150000–150099,150100–150199,150200–150299 subject to verified frozen records.
These are historical V1 identities, not recommendations for a NEW run.
Original cap24h. Recalculate actual used/remaining cost. No reset of accumulated time or silent budget extension.

A revised protocol must explicitly bind its own unchanged/changed fields and the reason. This sheet does not endorse existing V2 merely because it is implemented.

## Execute

1. Verify no live conflicting owner and no unresolved STOP. Respect the exact instruction's start/resume semantics.
2. Preflight receipts/hashes and cost against the accepted run identity. Reuse verified unchanged evidence, not mere file existence.
3. Launch one GPU/render job at a time through the accepted BAT/driver.
4. Restore full checkpoint/sampler/RNG/budget state on resume.
5. Record every attempted job and technical retry; never rerun for poor success.
6. Validate each cell's identity, reset completeness and record/trace integrity before marking it complete.
7. If cap, identity, auth or ownership fails, stop at the supported safe boundary and produce a truthful incomplete record.
8. Do not tune augmentation, learning rate, data, checkpoint selection or eval window during execution.

## Frozen analysis

Read raw verified episode records; pair C/T by optimizer seed and condition on policy-independent eligible resets.
Keep initial success, geometry exclusions, technical failure and policy failure distinct.
Require full intended attempt counts and at least80 valid resets per cell for the original scientific pass rule.
Missing cells must never be filled as success/failure or silently removed.

For each of3 pairs:
dG[k]=equal mean of four shifted(rateT-rateC).
dH[k]=home rateT-rateC.
Report all absolute rates/counts and every pair.
Original continuation screens:
mean(dG)>=.05;
at least2 positive dG;
mean(dH)>=0;
all models/cells complete;
all validity and authorized-cost gates pass.
If NEW protocol changes these, that change must have been approved/frozen before its outcomes; do not inherit selectively.

Intervals over3 pairs are approximate conditional summaries, df2. No pooled episode-level model-population inference, no directional winner selection and no independent-data confirmation label.

## Interpretation

PROMISING_CONDITIONAL_SIGNAL: passes frozen development screens; permits confirmation DESIGN only.
OBSERVED_TRADEOFF: observed home guard fails despite shifted gain; not proof of population harm.
NOT_WORTH_REPLICATION_AT_THIS_BUDGET: complete pilot fails the spending screen; wide uncertainty remains inconclusive scientifically.
TECHNICALLY_INCOMPLETE_OR_INADMISSIBLE: source/numeric/data/record/budget contract failed; no method verdict.
A failed numerical training contract takes precedence over interpreting apparent low success.

## Outputs and acceptance

TRAINING_COMPLETENESS.csv
CELL_COMPLETENESS.csv
EFFECTS.csv
COST_LEDGER.json
PILOT_DECISION.json/.md
FIGURE_DATA/ and deterministic figures
SOURCE_HASHES.json and OUTPUT_HASHES.json
Use a new accepted report directory; preserve historical reports.

Cross-check metrics with an independent small calculation, validate decision boundaries on fixtures and reconcile all30cells. If incomplete, output completeness/cost first.
No automatic new methods, extra seeds, confirmation campaign or S1 rewrite follows.
