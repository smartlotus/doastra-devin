# Stage07 — Evidence Ledger and L1 Scientific Output

TASK_ID:L1-A01 scoped / W01.
Goal: turn accepted evidence into a professional English L1 result without overstating its level.
This task may produce a technical/negative report before independent confirmation; a general methods claim requires its own supporting evidence.

## Mandatory working contract

Work only under C:/Users/28389/Desktop/doastraforgpt. Read AGENTS.md and the task-relevant project rules first. Do not access doastra; explicitly designated LeRobot dependencies are read-only.
Read 00_START_HERE.md together with this task. Inspect current file changes, run identities and processes before touching executable dependencies. Preserve other Agents' work and all historical runs, checkpoints, gates and reports.

This task sheet specifies work when assigned; its presence grants no new rollout, training, collection, pause/resume or publication authorization. Complete authorized development and CPU checks without ceremonial stops. Real execution uses the concrete instruction already applicable to its exact scope; never infer it from a PASS marker.
Do not stop another Agent's worker or clear a lock/STOP to make this task easier. If active code prevents editing, prepare an isolated project-local patch/new module and give the runtime owner a precise maintenance handoff.

All research artifacts and publication-facing text are English. User explanations may be Chinese.
Use existing state/control/identity infrastructure; do not introduce another coordinator state store.
Write dated or digest-bound new outputs, refuse accidental overwrite, record source hashes and distinguish observation from inference.
Default one owner per file. GPU/render jobs stay serial; unrelated CPU jobs may coexist.

## Inputs and scope

Accepted audit/disposition, original protocol and amendments, trained-model and evaluation ledgers, final analysis, costs and verified primary references.
N9/P0 are reusable evidence assets; reuse validated hashes/results when unchanged.
Only recompute claims actually used or contradicted by new evidence. Don't rerun every historical experiment.

S1 is a separate completed manuscript. Do not overwrite it, insert unexecuted L1 outcomes or imply Nature publication.
CubePlace material is included only with the task owner's accepted adjudication; withdrawn H8 positives are not resurrected.

## Evidence ledger

Create CLAIM_LEDGER.csv with:
claim_id; exact proposed statement; task; scope; observed/inferred;
dataset and model/optimizer counts; endpoint/denominator;
source path/row/hash; development/confirmation exposure;
method assumptions; permitted wording; unresolved limitation.

DATA_LINEAGE.csv distinguishes:
source demos, generation attempts, accepted demos, training/validation IDs, cohorts, optimizer seeds and eval resets.
EXPOSURE_LEDGER.csv records when outcomes became available for selection. New filenames do not make seen data blind.
COST_LEDGER.json separates historical sunk cost, repairs, failed attempts and incremental study cost.

## Choose the honest output type

- Empirical pilot: conditional same-pool controlled result; no independent-data claim.
- Independently replicated empirical study: unchanged method and new data cohorts support bounded effectiveness.
- Method paper: additionally demonstrate a substantive distinction from nearest methods and relevant controls.
- Negative result: distinguish excluded useful effects from low precision.
- Technical audit: numerical/identity defect and scope; do not convert a broken experiment into an algorithm negative.

No journal acceptance or novelty guarantee is permitted.

## Writing and figures

New directory papers/l1_<task>_<date>/; preserve older manuscripts.
Write English title, abstract, methods, results, discussion, limitations, data/code statements and figure captions.
Figures derive deterministically from accepted tables; no generated result imagery.
Show all cohorts/seeds and absolute rates, not only averages or favorable directions.
Name custom simulator predicates; don't compare rates across incompatible PushT/CubePlace/standard benchmarks.
Disclose corrected/retired runs and why they are excluded from the intended efficacy claim.

Required files:
manuscript_en.md
CLAIM_LEDGER.csv
DATA_LINEAGE.csv
EXPOSURE_LEDGER.csv
figure_data/
build_figures.py or existing equivalent
NUMERICAL_VERIFICATION.json
REPRODUCTION_GUIDE.md
LIMITATIONS_AND_NEGATIVE_RESULTS.md
SOURCE_HASHES.json

## Verification

Recompute paper numbers against source tables; test wrong denominator/missing model and changed checkpoint identity.
Inspect actual rendered figures for units, axes, legends and intervals.
Check all citations and source versions; no internal chat-reference placeholders.
Render/export PDF or DOCX only if requested or part of the assigned delivery; preserve editable source if unavailable.
Any unavailable experiment or authorship field remains explicit, never fabricated.

## Delivery boundary

Return scientific status, artifact paths, numerical checks, unsupported claims removed and remaining author/editorial decisions.
Do not trigger new experiments to improve the story.
Submission, public release, merges and real-robot claims require their own applicable authorization. Code backups follow the project policy and do not imply publication of data.
