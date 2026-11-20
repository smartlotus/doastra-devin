# N8B Replication Closure and the Next Research Decision

Review cutoff: 2026-09-21, 16:16 China time. This document supersedes the operational snapshot in plans/20260921_n8b1000_complete. Read fresh receipts before acting.

## 1. Assignment and authority

The planning Agent reviews evidence and specifies work. The existing execution Agent owns the active campaign. This document does not launch another experiment, authorize a restart, expand a budget, or authorize publication.

All new files belong under C:/Users/28389/Desktop/doastraforgpt. Do not access doastra. Treat the designated LeRobot dependency as read-only. Preserve original runs, manifests, gates, checkpoints, frozen designs and historical reports. Retain the current TUI and STOP/resume semantics.

## 2. Verified progress

| Branch | Training | Evaluation | Status at review |
|---|---:|---:|---|
| N8B1000 | 4/4 complete | 4/4 PASS | COMPLETE |
| N8B4000 | 4/4 complete | 3/4 PASS | Fourth evaluation RUNNING |
| N8A schedule isolation | 2/2 complete | 2/2 complete | Existing results available |
| Analysis correction | Pending | Pending | Source hashes unchanged since previous review |

The N8B4000 heartbeat was updated at 16:16:15 and named eval_i_d24_4304_r4000, with 0/150 recorded episodes. It had used 23,682.7 seconds of its 43,200-second cap. Zero recorded episodes immediately after startup is not evidence of a stall. This is persisted-state evidence, not independent operating-system process-identity verification.

The fourth training terminal reports COMPLETE, updates=4000, schedule_updates=4000, and step_004000. Do not retrain it.

### Completed same-seed results

Each completed cell contains 150 observed episodes and 148 valid episodes.

| Optimizer seed | 1000-step successes | 4000-step successes | Change, percentage points | Gain / loss pairs | Raw exact McNemar p |
|---|---:|---:|---:|---:|---:|
| 4301 | 6/148 (4.05%) | 13/148 (8.78%) | +4.73 | 10 / 3 | 0.0922852 |
| 4302 | 4/148 (2.70%) | 21/148 (14.19%) | +11.49 | 19 / 2 | 0.000221252 |
| 4303 | 4/148 (2.70%) | 18/148 (12.16%) | +9.46 | 16 / 2 | 0.00131226 |
| 4304 | 5/148 (3.38%) | Pending | Pending | Pending | Pending |

For the completed first three seeds only, the descriptive mean changes from 3.15% to 11.71%, or +8.56 percentage points. This is not the final four-seed estimate.

The planner independently joined the gate-referenced episodes.csv tables by reset seed and retained jointly valid rows. Both-success counts were 3, 2 and 2. The p values above use the exact two-sided binomial tail over discordant pairs. They are unadjusted interim diagnostics, not a completed family analysis. Full duplicate checks, trace identity checks, confidence intervals and four-member multiplicity correction remain execution tasks.

## 3. What changes scientifically

The new results strengthen the evidence that the longer Diffusion training recipe improves home performance across multiple trained models. The earlier increase is no longer supported only by old seed 4202. Do not summarize this as proof that Diffusion cannot learn or that additional training is useless.

However, this intervention changes both the update count and the cosine-schedule denominator from 1000 to 4000. Attribute the result to the longer recipe, not to update count alone. The experiment uses the same fixed 24-demonstration pool and a repeatedly used development reset window, 86000–86149. Four optimizer seeds are four training replicates; episodes are not independent training replicates.

The current study has two connected questions:
1. Under what data and training conditions can these policies learn the home task?
2. Once home learning is credible, how does success change with spatial displacement?

N8B addresses the first question. It does not establish spatial generalization, a universal boundary, superiority of an architecture family, or transfer to real hardware.

Existing N7 ACT results remain evidence about their specified trained checkpoints and recipes. Comparing their 35/148 and 39/148 d24 outcomes with new Diffusion results is descriptive unless a separate comparison family and its post-observation status are declared. Do not silently expand the frozen N7 family.

## 4. Execution order and owners

| Task | Owner | Dependency | Completion artifact |
|---|---|---|---|
| C0: Finish and seal N8B | Existing runtime owner | Current authorized campaign | Receipt inventory and completeness ledger |
| C1: Repair PF2 semantics and routing | One analysis-code owner | Safe code boundary or campaign completion | Patch and regression evidence |
| C2: Recompute final comparisons | Analyst | C0 + C1 | Immutable analysis package |
| C3: Synthesis and paper revision | Writing Agent | Accepted C2 | English manuscript and claim ledger |
| C4: Design spatial follow-up | Planning Agent / design executor | C2 interpretation | Reviewable protocol; no automatic launch |

No two Agents edit the same source files. During the live run, prepare the analysis patch as a document if dependency isolation cannot be proved. Do not hot-edit scripts/src/configs consumed or fingerprinted by the active campaign. The simplest safe handoff is to apply C1 after the final evaluation closes.

## 5. C0 — Runtime closure

1. Re-read runs/n8b_replicate_4000u_b10/heartbeat.json and the fourth eval gate.
2. Leave the existing operator in control. Do not restart either branch.
3. Require four training terminal receipts at the correct update count and four PASS eval gates in each branch.
4. Require 150 observed episodes per cell and reconcile each valid denominator with explicit initial-success exclusions. Do not force 148 if the records disagree.
5. Verify the campaign terminal is COMPLETE. If nodes are complete but the terminal is missing, diagnose the discrepancy without fabricating a terminal.
6. Record checkpoint paths, input identities, gate/CSV hashes, code versions, reset window and timestamps in the new package.
7. On a genuine budget or integrity failure, preserve partial evidence and report the failure. Do not relax gates or expand budgets.

Acceptance: all eight evaluations across both recipes are individually accounted for, including any failures. Final inference requires all four planned pairs.

## 6. C1 — Analysis repairs, still outstanding

### C1a: Power interface

Files: scripts/pf2_paired.py, scripts/pf_evidence.py, tests/test_pf_evidence.py or a focused new test file.

The current caller supplies discordance_sensitivity(n, loss/n). The helper's second positional parameter is target_power. Thus observed reverse-discordance is accidentally interpreted as the desired power, while prose still says 0.8.

Required implementation:
- Pass target_power=0.8 and alpha=0.05 explicitly.
- Supply nuisance loss assumptions through the named loss_rates parameter.
- Make optional arguments keyword-only, or implement an equally effective API guard.
- Generate all prose headings and summaries from returned metadata. Search both the table heading and the short summary for hardcoded power claims.
- Keep post-observation precision separate from evidential interpretation.
- Do not alter successes, paired differences, standard errors, intervals or exact p values as a side effect of this repair.

Regression requirements:
- Exercise the actual analyse-to-report path with a nonzero observed loss rate.
- Assert target power remains 0.8 and all emitted metadata/prose agree.
- For n=148, true loss rate=0 and gain rate=0.015, two-sided exact McNemar power at alpha=0.05 is 0.0248543633990.
- At the 0.001 gain grid, the first zero-loss gain reaching 0.8 power is 0.053, with power 0.8015338440711.
- Independently compute the zero-loss fixture as P[Binomial(148,p)>=6]; do not copy the implementation into the test.

### C1b: Separate contrast outputs

Current N8A and N8B wrappers both target reports/post_n8_final; PF2 resolves to one pf2 directory with fixed filenames. Existing N8A output therefore blocks the next contrast. Do not solve this with overwrite.

Implement explicit, validated contrast destinations in a NEW package:
- pf2/schedule_S_minus_D/
- pf2/duration_F_minus_S/
- pf2/combined_reference/
- pf2/new4_within_seed_recipe/

Update scripts/pf_evidence.py indexing and scripts/write_bat_launchers.py / affected generated launchers consistently. Use a stable contrast identifier in metadata. Enforce output containment, preserve legacy reports and refuse accidental repeat writes.

Tests must prove that two different contrasts coexist, earlier bytes are unchanged, duplicate output refuses safely, and the package index resolves to the correct narratives. Retain strict refusal of incomplete final scopes.

Deliver implementation/test evidence and source hashes. A planner's recommendation is not evidence that a fix has been applied.

## 7. C2 — Final analysis package

Create reports/post_n8_closure_<timestamp>/ after the dependencies pass. Do not replace reports/post_n8_final.

Required files:
- INDEX.md
- SOURCE_HASHES.json
- CELL_COMPLETENESS.csv
- METHODS_AND_CORRECTIONS.md
- CLAIMS_AND_LIMITATIONS.md
- FINAL_SYNTHESIS.md
- TEST_EVIDENCE.md
- The four PF2 contrast directories above
- pf4/ containing the frozen supplementary N8B results

### Primary new-seed replication

Compare 1000 versus 4000 for seeds 4301–4304 individually. Verify unique reset keys, condition, common reset set, exclusions, checkpoint identity, recorded initial-state compatibility and the stochastic inference-stream limitation. Same reset numbers alone are insufficient.

Report both-success, both-failure, gain, loss, denominator, risk difference, paired SE, declared intervals, exact two-sided McNemar p and Holm adjustment across the four planned seed contrasts. Require all four cells; never publish the first three as a complete family.

Summarize the four seed effects with all points, mean and range. Do not pool episodes into a model-population claim. Keep old seeds 4201/4202 separate, with any six-seed view explicitly supplementary and historically adaptive.

### Schedule and duration decomposition

Use existing old-seed endpoints:
- D: N6D, 1000 updates / schedule 1000; successes 4,4.
- S: N8A, 1000 updates / schedule 4000; successes 9,5.
- F: N6F, 4000 updates / schedule 4000; successes 6,18.

Compute S-D, F-S and F-D from matched records. On a common valid set, F-D=(S-D)+(F-S) is an arithmetic identity, not causal mediation. Document any differing training history or unavailable intermediate checkpoint. Two old seeds cannot establish a universal schedule mechanism.

Run the existing frozen 16-comparison N8B matrix without refreezing, changing membership, or calling its cross-seed pairings independent training replicates. Keep the specified eight-comparison families separate from the four primary same-seed recipe comparisons.

Acceptance: every numerical claim traces to a source row; method parameters match prose; complete and partial scopes are unambiguous; all corrections preserve historical evidence.

## 8. C3 — Stage output and paper

A useful stage output is a reproducible empirical account of data-limited imitation learning, training-recipe sensitivity and the limits of interpreting spatial failures before home calibration.

Create a new English paper version; retain papers/20260917_complete_student_study. Use the accepted package as its only numerical source for the new sections.

Required figures:
1. Study timeline separating exploratory checks, controls and replication.
2. Four paired seed lines from 1000 to 4000, with counts and all runs shown.
3. D/S/F old-seed decomposition.
4. Evidence map separating home learning, spatial robustness and untested claims.

Use deterministic plots from actual data; no generated scientific result imagery. Do not use pooled binomial error bars as uncertainty across trained models. Label reused development windows and simulation-only scope. Manuscript completion is not acceptance by a journal; make no acceptance guarantee.

## 9. C4 — Next research direction, design only

Preferred direction after closure: a controlled spatial-robustness study using calibrated, frozen policies. Avoid another open-ended race to increase training updates.

Prepare NEXT_SPATIAL_PROTOCOL.md with the following decisions made before new outcomes:
1. Define the target estimand: loss of success as target/object/joint displacement changes, conditional on the chosen training-data regime.
2. Choose a small explicit set of displacement magnitudes and directions. Separate interpolated support, held-out positions and extrapolation; record coordinates and units.
3. Retain a home anchor for every model. Predefine an absolute practical success criterion if claiming an operational boundary. Until that criterion is justified, report a response curve rather than inventing a boundary.
4. Freeze checkpoint selection using development evidence only. Disclose different ACT/Diffusion budgets and recipes; matching update count is not matching compute.
5. Use a new reset window excluded from selection and debugging. Audit initial task states, not merely reset integers.
6. Preserve optimizer replicates. If testing a data-allocation improvement, add independently generated expert cohorts with matched demonstration counts; repeated subsets of one pool do not provide that replication.
7. Predefine failure categories and sample traces deterministically across successes and failures. Do not select only visually persuasive cases.
8. Provide a resource estimate from actual completed node timings. Do not sum duplicated per-episode batch wall times.
9. Define a finite stopping rule and an explicit decision on whether the current evidence is sufficient to stop at a stage paper.

Candidate follow-ups must be ranked, not all launched:
- Priority 1: spatial evaluation of a small frozen, calibrated model set.
- Priority 2: if calibration remains poor, a bounded learning-contract/recipe diagnostic before interpreting spatial failure.
- Priority 3: a matched-size data-allocation intervention across independent expert cohorts, if spatial degradation is reproducible.
- Lower priority: routing, distillation, larger model sweeps and real-robot transfer. Current evidence does not require them.

If seed 4304 improves, describe consistency across these four runs with the actual uncertainty. If it is flat or negative, report heterogeneous recipe effects; do not dismiss the other three as artifacts or change seeds. Neither branch automatically authorizes N9.

## 10. Final handoff gate

The execution Agent must return exact artifact paths, tests run, source hashes, completeness status, unresolved limitations and a concise claim-by-claim conclusion. The planning Agent then selects the next bounded experiment or closes the stage. No new GPU workload follows automatically from this document.

Review scope: current receipts, gates, gate-referenced CSVs, selected analysis code, config and launcher inspection. No model execution, trace replay, full integrity verification, runtime control or production-code change was performed by this planning review.
