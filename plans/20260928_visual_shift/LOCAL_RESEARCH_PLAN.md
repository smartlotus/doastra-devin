# Local Research and Execution Plan — ACT Visual-Shift Pilot

Protocol: L1_VISUAL_SHIFT_PILOT_V1.
Date: 2026-09-28. Track: L1 / PushT.
Design source: webhelp/r6/NEXT_CANDIDATE_CHARTER_AFTER_P0.md.
Status: accepted as the candidate design for local admission and implementation planning. Formal training/evaluation still requires a separate user launch instruction.

## 1. Scientific decision

Test ONE intervention: training-only small whole-image translation.
Question: on the fixed24-demonstration pool and the same5000-update ACT A0 recipe, does adding this augmentation improve closed-loop physical joint-shift success without an observed mean home loss?

This is a controlled empirical baseline/transfer study, not a new augmentation algorithm or proof of spatial equivariance.
N9 is complete and supplies development motivation. The paired-Wilson attempt allocator failed its screen and stays closed. The unavailable six-coordinate substitution stays closed. No new demonstration collection, perception estimator, encoder replacement, Diffusion arm or CubePlace task is included.

The r6 scientific rules are retained. This local plan binds implementation details and missing evidence; it does not authorize tuning amplitude/probability or replacing the experiment after outcomes.

## 2. Known local facts — do not rediscover them

- Inputs: cam_top and cam_side RGB, each3x224x224, plus five joint-state values.
- src/spatial/student_data.py CachedDataset.batch converts cached images to CHW float32 divided by255; the inspected loader path contains no random spatial transform.
- src/spatial/student_train.py update currently calls pre(dataset.batch(...)) before policy.forward.
- A5000-update recipe already exists in configs/student.json.training and student_train.train_spec().
- The read-only environment's action setter describes absolute mocap target x/y and assigns them to mocap_pos, not image pixels. Preserve the existing action normalization/postprocessing and verify this call path once in admission.
- Privileged object/target geometry remains expert/diagnostic-only.
- Generalization adapters already support source integrity, train-only normalization and final-checkpoint requests. New visual augmentation and its execution integration are not yet implemented.

A complete transform-path check is still needed: the loader alone does not establish absence of augmentation in processors/model internals.
Do not upgrade dependencies or swap upstream implementations to match an external paper.

## 3. Matched control and treatment

C: the intact bound local training recipe.
T: exactly C plus this augmentation before image normalization.

For each sampled training example:
1. Draw a Bernoulli with p=.5 using a dedicated augmentation RNG.
2. If false, preserve BOTH images exactly.
3. If true, independently per camera draw integer dx,dy uniformly from[-8,+8], including zero.
4. Replicate-pad each side by8 pixels.
5. Slice224x224 from padded origin(8+dy,8+dx). Positive offsets move visible content in the opposite direction.
6. If multiple history frames are present, use one camera-specific offset throughout that example's history.
7. Keep joint state, action chunk, masks, sample/time indices and all other fields unchanged.

No interpolation, resizing, image reflection/rotation or pixel-to-mm equivalence.
Evaluation/validation augmentation is always disabled. No test-time crop averaging.
The central208x208 source region survives all allowed offsets; border information can be removed. Do not call the transform invertible/information-preserving.

This perturbs the pictured robot/background too, unlike moving only physical object/target. Any benefit is an empirical transfer result; generic regularization and border effects remain alternative explanations.

## 4. Data and recipe binding

Use the exact24 training IDs in N9's frozen training-support audit:
runs/n9_spatial_response_5703c375964a/TRAINING_SUPPORT_AUDIT.json
Cross-check against the final report's support block and source bundle:
runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json.

Do NOT use configs/student.json n=20/group-selection fields. Only its verified training recipe is reused.
No new data membership, no validation-driven selection, no extra demonstrations and no use of unused pool images to estimate statistics.

Initial recipe to bind, already present locally:
- updates5000; microbatch4; gradient accumulation4 (16 sampled examples per optimizer update);
- Adam, lr1e-4, weight decay1e-6; gradient clipping10;
- warmup500; cosine denominator5000;
- checkpoint_every1000; float32; ImageNet backbone with randomly initialized policy components;
- ACT A0 n_action_steps6, no temporal ensemble;
- prediction chunk/history/CVAE weights, image processors and backbone identity: copy and hash actual existing config, do not guess.
- Final step005000 is the scientific checkpoint, even if the reused trainer's terminal.checkpoint points to validation-best.

Both arms share identical train-only stats, pretrained assets, sample-index stream and initial parameter hashes within a seed pair.
Do not refit image statistics after augmentation.
Any inherited non-spatial augmentation remains identical across arms; inherited spatial randomization triggers OVERLAPPING_EXISTING_INTERVENTION and returns to the planner rather than silently changing the comparison.

Use a local augmentation generator whose state is checkpointed. It must not consume Python/NumPy/Torch sampler, dropout or CVAE global RNG streams. A reproducible offset sequence is attached to sampled-example occurrences, not permanently fixed per demonstration.
Record numerical nondeterminism rather than asserting bitwise repeatability beyond tests.

Validation loss on pre-existing allowed validation material may remain a diagnostic if required by the bound trainer, with no checkpoint/recipe choice; bind its exact IDs and cost. No additional policy-evaluation sweep is introduced.

## 5. Fixed pilot matrix and data roles

One historical data pool x2 arms x3 optimizer seeds =6 trained models.
No independent-data cohort claim.
Five evaluation conditions:
home; joint_x_m020; joint_x_p020; joint_y_m020; joint_y_p020.
100 attempted resets per model/condition =30 evaluation cells and3000 episodes.
No target-only, diagonal, rotation or40mm additions.

Reserve three unused optimizer seeds and three disjoint100-reset evaluation windows from the current project registry.
Within each seed pair, C/T and all five conditions share the intended reset IDs.
Exact integers remain UNBOUND in the planning draft. Record all overlaps checked before freeze; never invent a certified-free range.
New reset windows are prospective development validation. The geometries were chosen with knowledge of N9; do not claim blind geometry discovery or independent-data confirmation.

Success: xy distance<=.015m AND yaw error<=5deg within1000steps, matching environment termination.
Determine geometric/initial-success eligibility before policy inference and share it across C/T.
Require at least80 valid resets per cell. No outcome-based replacement or silent intersection of technical failures.
Report invalid, initial-success, policy-failure and technical-failure counts separately.

Primary per-seed effect:
dG[k] = mean over the four shifted conditions of(rate_T-rate_C).
Home per-seed effect:
dH[k] = home_rate_T-home_rate_C.
Report mean across three seed pairs, all individual effects and all absolute rates.
Do not pool conditions/episodes as independent training replicates or subtract home as if it eliminated task difficulty.

## 6. Decision and uncertainty

Advance to proposing independent-data replication only if:
- all6 final models and30 cells technically complete;
- every cell has>=80 valid resets;
- mean dG>=.05;
- at least2 of3 dG values strictly positive;
- mean dH>=0;
- the approved total active-time cap is not exceeded.

These are frozen spending screens. They are not significance or population home-noninferiority tests.
A true zero home effect may fail the observed nonnegative-mean screen; retain this acknowledged limitation rather than changing the threshold after outcomes.

Report two-sided t intervals over the3 paired effects, df2, as approximate conditional summaries; show the raw differences because n=3 is small.
No confirmatory direction-by-direction p-values, no independent-data population claim and no bootstrap promise that thousands of rows compensate for3 training pairs.

Verdicts:
- PROMISING_CONDITIONAL_SIGNAL: all screens pass; design replication, do not launch it.
- OBSERVED_TRADEOFF: shifted screen passes but observed mean home effect<0. Name it an observed trade-off, not proven population harm.
- NOT_WORTH_REPLICATION_AT_THIS_BUDGET: complete pilot misses shifted screen. Wide intervals remain scientifically inconclusive.
- TECHNICALLY_INCOMPLETE_OR_INADMISSIBLE: input, technical, resource or completeness condition fails; no efficacy verdict.

No fourth seed, alternative checkpoint, larger augmentation or new window after results.
Stopping one configuration does not disprove all visual augmentation.

## 7. Local admission — one bounded session

Owner: execution Agent. Limit4 active CPU-analysis hours, no rendering/model inference/training.
Produce reports/l1_visual_shift/admission_<timestamp>/ADMISSION.md and a machine-readable receipt.

Inspect only:
1. Exact5000-update training config and final-checkpoint selection.
2. Image-transform call chain: cache -> loader -> processor -> ACT input.
3. Decoder/action frame and inverse normalization.
4.24 IDs and shared train-only normalization.
5. Sampler/global RNG and checkpoint/resume contents.
6. Existing evaluation identity/eligibility interfaces.
7. Available training/evaluation timing receipts and seed registry.
8. Fixed border-image fixtures.

Fixtures: first4 sorted d24 IDs, first/middle/last valid training frame, both cameras; original plus four extreme offset combinations. Render from existing cached images only, no new simulator work.
Record identified complete erasure of a task-critical cue as an admission failure. Do not tune amplitude based on later policy outcomes. Limited visual inspection is not a proof of universal observability.

Admission verdicts: ADMISSIBLE; OVERLAPPING_EXISTING_INTERVENTION; or a precise BLOCKED/INADMISSIBLE reason.
Do not automatically rotate to spatial-softmax/PRISM, crop amplitude search or a new coordinate extractor.

## 8. Development deliverables

Suggested new module paths:
research/generalization/visual_shift.py — pure transform and private RNG state.
research/generalization/visual_shift_training.py — thin project-local trainer adapter.
research/generalization/visual_shift_pilot.py — freeze, dispatch, status, budget and report binding.
research/generalization/visual_shift_analysis.py — complete matrix and paired effects.
configs/generalization/l1_visual_shift_v1.json — derived executable config, not the planning draft.
tests/test_visual_shift.py
tests/test_visual_shift_pilot.py
docs/L1_VISUAL_SHIFT_OPERATOR_GUIDE.md

Reuse existing training/evaluation/state tools; avoid copying entire legacy coordinators. Any shared hook must preserve legacy defaults and pass affected tests. No hot changes to another Agent's active runtime.
Historical src/scripts/config fingerprints and N9 records are not rewritten.

Provide clearly named start/resume/pause/status BAT controls using existing detached-worker conventions.
Monitoring stays read-only. Ordinary CPU Python tasks do not block a GPU workload by name.
Use a fresh run identity binding augmentation formula, RNG algorithm/state, source code, all data/model/recipe fields and evaluation windows.

Planned output root:
runs/l1_visual_shift/<protocol_digest>/
reports/l1_visual_shift/<protocol_digest>/
Do not create scientific completion receipts from synthetic tests.

## 9. Checkpoint and timing-prefix requirements

Restore weights, optimizer, scheduler, sampler, global RNG, augmentation RNG, counters and accumulated budget.
Do not resume from weights alone or treat a best checkpoint as the final model.

If existing timing records are insufficient, after explicit pilot/prefix authorization run ONLY the first100 updates of the first C/T pair. These prefixes count inside their5000 steps, not as extra models.
Crucial: from update0 the recipe and scheduler denominator remain5000; do not set total updates to100 to create a timing run.
Save an additional complete prefix checkpoint at100 without changing scientific final-checkpoint selection or the normal1000-step milestones.
Resume both prefixes exactly. Test continuous versus interrupted offset/sample sequences on fixtures before using real prefixes.
No pilot performance decision from100-step loss or rollouts.

## 10. Resource accounting

Proposed entire pilot cap:24 active GPU/render hours, subject to user authorization.
No expert generation is budgeted.
Historical ACT evaluation anchors:922.406 and970.766 seconds/150 episodes ->6.310573 s/episode.
3000 episodes ->5.259 hours at old rate; new policies may differ.

Require:
1.25*(3*T_C +3*T_T +T_eval_C+T_eval_T+T_overhead) <=24hours.
Use measured full5000-step projections and whole-job evaluation times. Do not sum duplicated per-episode batch wall time.
Before new evaluation timing exists, use the r6 conservative2x evaluation scenario (10.518h), leaving8.682 unbuffered hours for six training jobs plus overhead.
That means the timing constraint is material, not presumed satisfied.

Include model loading, checkpointing, rendering, retries and prefix overhead. Count prefixes once, not twice.
Retain the inherited per-training-job cap as an additional bound if applicable, but the24h global cap takes precedence.
If forecast does not fit, stop before the full matrix and return measured facts; do not remove controls/seeds or raise the cap silently.
A maximum one technical retry per unchanged logical job is allowed within the cap; choose first technically valid completion, never best outcome.

## 11. Required verification

- Identity path leaves both images bitwise unchanged.
- All289 offset combinations per camera match a pad-and-slice reference on synthetic fixtures.
- Correct crop-origin sign, shape, dtype, range, shared Bernoulli and camera-specific/history-shared offsets.
- State/actions/masks/time indices unchanged.
- Eval/validation cannot invoke stochastic augmentation.
- Dataset membership, normalizers and initial parameter hashes match C/T.
- Private augmentation RNG does not advance global RNG or sampler.
- Continuous/resumed transforms and training sample indices match at the declared boundary.
- Full5000-step schedule persists through100-step timing prefix.
- Duplicate job rejection, incomplete matrix refusal, global/per-job budgets and fixed final checkpoint.
- Initial-success masks are policy independent; condition and macro weighting are correct.
- All screen boundary cases and no inference from technical PASS.
- BAT controls and read-only monitor; preserve unrelated processes and files.

Select meaningful affected regression suites; no need to rerun retired power simulations or N9 policy episodes.

## 12. Execution work packages

| ID | Owner | Work | Gate/output |
|---|---|---|---|
| V0 | Local executor | Bounded admission and config binding | ADMISSION.md, source evidence and border fixtures; no GPU |
| V1 | Developer | Transform, private RNG and thin trainer hook | Pure tests and source diff |
| V2 | Developer/reviewer | New pilot coordinator, final-checkpoint binding, BAT/TUI and analysis | Regression evidence; proposed exact commands |
| V3 | Operator, only when authorized | Optional charged100-step timing prefixes | Measured forecast; full-state resume proof |
| V4 | Operator | Authorized fixed6-model/3000-episode pilot | Complete ledger or honest bounded stop |
| V5 | Analyst | Recompute per-seed effects and apply screens once | PILOT_DECISION.md and machine-readable verdict |

No independent reviewer is assumed to have approved anything yet. Another Agent may review a concrete diff without sharing file ownership.
Do not pause implementation because formal launch is not yet authorized: complete V0–V2 and command documentation first.

## 13. Required final package

BINDING_MANIFEST.json
DATA_AND_NORMALIZATION_RECEIPT.json
SEED_WINDOW_AUDIT.json
AUGMENTATION_SPEC.json
SOURCE_HASHES.json
TEST_EVIDENCE.md
COST_FORECAST.json
TRAINING_COMPLETENESS.csv
CELL_COMPLETENESS.csv
PAIRED_EFFECTS.csv
PILOT_DECISION.json
PILOT_DECISION.md
OUTPUT_HASHES.json

Separate planned, implemented, tested, trained, evaluated and scientifically supported status.
The final report must retain absolute success and all3 seed effects, state its single-pool limitation, and identify any uncertainty rather than promising a methods paper.

## 14. Handoff and completion boundary

The web literature review is sufficient to justify THIS admission task; no broad new search is needed.
Local operator details are the remaining prerequisites, not a return to candidate hunting.
If admitted and affordable, this experiment tests actual student utility, unlike the completed quota screen.
If not admitted or if the fixed pilot fails, preserve the negative/incomplete result and stop this configuration.
Independent-data confirmation is a later research decision; no12-cohort/36-model/120h plan is inherited.

All new files remain under doastraforgpt. Do not access doastra; designated LeRobot dependencies are read-only.
