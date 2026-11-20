# Next-Stage Execution Plan: Finish N7 Analysis and Close the Evidence Package

Date: 2026-09-20  
Project: C:/Users/28389/Desktop/doastraforgpt  
Role of this author: planning and read-only review. Implementation and runtime ownership remain with the execution agents.  
Scope: reporting correctness, final matched comparison, and research closure. No new training or evaluation is authorized by this document.

## 1. Current position

N7 completed at 2026-09-20 05:55:00 UTC (13:55 China time): four nodes, 600 recorded episodes, all four gates PASS. Its elapsed receipt is approximately 3969 seconds against a 7200-second cap.

The previous instruction to launch N7 is now obsolete. Do not restart it or rerun N6F.

The execution team has also produced reports/post_n6f_final_v3_20260920, correcting the prior standard-error scaling, paired-power model, manifest handling and stage output layout. Treat those completed fixes as progress; do not repeat their implementation from scratch.

The remaining work is principally CPU-only:
1. Correct one residual confidence-level mismatch.
2. Repair the PF-4 real-path parser and strengthen final acceptance.
3. Analyze the already frozen twelve N7 comparisons.
4. Produce a final synthesis and new English manuscript.
5. Stop further experiments unless a separately justified scope is authorized.

## 2. Latest verified observations

### 2.1 Final N7 ACT cells

| Demonstrations | Optimizer seed | Success/valid | Planned/recorded |
|---|---:|---:|---:|
| 8 | 3101 | 22/148 | 150/150 |
| 8 | 3102 | 19/148 | 150/150 |
| 24 | 3101 | 35/148 | 150/150 |
| 24 | 3102 | 39/148 | 150/150 |

This is ACT A0 using existing N5 checkpoints, not new training. N7's terminal inherits scope=n6b_diffusion_eval, but its config and record variants identify ACT. Preserve the historical terminal and flag the metadata label, rather than calling N7 a Diffusion experiment.

### 2.2 Relevant Diffusion baselines on the same reset window

| Demonstrations | Updates | Seed 4201 | Seed 4202 |
|---|---:|---:|---:|
| 8 | 1000 | 8/148 | 7/148 |
| 24 | 1000 | 4/148 | 4/148 |
| 24 | 4000 | 6/148 | 18/148 |

N7, N6D and N6F use home resets 86000–86149. Equal seed labels are not sufficient by themselves to certify identical simulator states; PF-4 must finish the trace-based audit.

The ACT point estimates exceed these Diffusion point estimates for all registered model pairings. This is a descriptive statement from marginals, not the final paired significance result or evidence of architecture-wide superiority.

The old N6E window 87000–87149 stays separate. Do not pool its episodes into N7.

### 2.3 N6F inference after the repaired v3 statistics

The v3 PF-2 package includes both models:
- 4201: 4/148→6/148; gain/loss 5/3; exact McNemar p=0.7265625.
- 4202: 4/148→18/148; gain/loss 15/1; exact p=0.000518798828125.

The standard error now uses the n−1 sample variance of the paired differences divided by n. Its values differ slightly from the prior plug-in fixtures because the declared convention changed correctly.

Do not report “4000 updates never helped.” The second model improved under the budget-plus-cosine-schedule intervention. Do not report that all undertraining explanations have been resolved either.

### 2.4 What remains pending

At the review cutoff the v3 INDEX lists:
- N7_CONTRAST_MATRIX.json: present, frozen.
- N7_MATCHED_COMPARISONS.csv: not written.
- N7_PAIRING_AUDIT.json: not written.
- N7_MATCHED_REPORT.md: not written.

The twelve-comparison matrix was frozen at 2026-09-20 00:09:37 +08:00 with zero N7 outcome records present. Preserve that exact artifact. Do not run --freeze again now that the outcomes exist.

## 3. Reviewed implementation progress

Confirmed in source and generated artifacts:
- Corrected mean-standard-error scaling and explicit Wald naming.
- Paired trinomial power implementation replacing independent binomial discordance counts.
- Frozen embedded configs preferred over mutable config paths.
- Dynamic execution-state helpers.
- Separate pf1/pf2/pf3/pf4 output directories.
- Versioned v2/v3 packages and superseded-file history.
- N7 matched-reset design with eight same-update and four budget-mismatched comparisons.
- Launcher changes addressing the wrong Python interpreter, prefix validation and stale-heartbeat acceptance.

Do not introduce new runtime/launcher refactoring to complete this analysis task. Several runtime scripts were still being edited near the review time; lack of a campaign lock does not establish exclusive file ownership.

The v3 PF-3 summary reports 1660/1660 records audited across 18 nodes, no recorded geometry/predicate disagreement, and checkpoint presence checked. It explicitly says checkpoint hashing was not performed. That coverage predates N7 and must not be relabeled as an audit of N7's 600 episodes.

## 4. P0 — Correct the conservative interval's alpha allocation

**Owner:** statistics implementation agent.  
**Files:** scripts/pf_evidence.py, tests/test_pf_evidence.py; update reporting labels in PF-2/PF-4 if required.

### Observed defect

paired_risk_difference calls:
- clopper_pearson(gain, n)
- clopper_pearson(loss, n)

The helper defaults to alpha=0.05 for each marginal interval. Both intervals are therefore 95%, while the combined interval is described as having at least 95% joint coverage by the union bound.

That argument only guarantees at least 90% joint coverage for two 95% marginal intervals. This does not prove that the actual contrast coverage is always below 95%; it means the stated 95% guarantee is not justified by the implementation and proof.

### Required change

For a target two-sided contrast confidence of 1−alpha_total:
- Set alpha_total=0.05 by default.
- Call each marginal Clopper–Pearson interval with alpha_component=alpha_total/2=0.025.
- Each marginal interval is then 97.5%, with tail probability 0.0125.
- Return the contrast interval [L_gain−U_loss, U_gain−L_loss].
- Persist target and component alpha values and the interval method name in the output.

Keep the Wald interval separately labeled. Do not rename either interval as Miettinen. Pointwise confidence is not family-wise confidence over eight or twelve comparisons.

The point estimates and exact McNemar counts/p-values should not change because of this correction. The conservative endpoints will change.

### Required tests

- Verify the helper is actually called with component alpha=0.025.
- Check endpoints against an independent trusted implementation or direct independently coded binomial-tail inversion.
- For all-tied n=148, gain=loss=0, the conservative interval must be:
  [−u,+u], where u=1−0.0125^(1/148), under this construction.
- Swapping gain/loss negates the estimate and reverses endpoints.
- A higher confidence level widens or retains the interval.
- Restoring default alpha=0.05 at either component call must make a test fail.
- Keep the already repaired standard-error and paired-power regression tests.

This is an analysis correction, not a reason to rerun the robot experiments.

## 5. P0 — Repair the PF-4 path parser against the actual frozen matrix

**Owner:** analysis implementation agent.  
**Files:** scripts/pf4_n7_matrix.py and focused PF-4 tests.

### Deterministic failure found by inspection

The frozen label is:
runs/n7_act_paired/eval_g_d8_3101_final

prepared() currently uses label.split('/', 1), producing:
- run_name = runs
- node = n7_act_paired/eval_g_d8_3101_final

It then attempts int(node.split('_')[3]), whose token is g. This raises ValueError before a real comparison can be analyzed.

This is not a failure of N7's model or evaluation records. The analysis implementation was not exercised adequately against its real persisted label shape.

### Required change

- Parse registered paths using explicit path components.
- Validate the resolved directory stays inside the project's runs root.
- Extract the run directory and node basename correctly.
- Prefer the frozen comparison fields and registered manifest node identity over inferring every attribute from filename substrings.
- Resolve the exact requested node; never silently substitute another node with matching arm/seed.
- Require the loaded policy, dose, update count, condition and checkpoint to match the frozen comparison.
- Reject missing/malformed content_sha256 in load_frozen; do not treat an absent checksum as an acceptable frozen design.

Do not change the matrix labels or regenerate the matrix to accommodate a broken parser.

### Required tests

Use actual representative frozen labels for:
- N7 ACT d8 and d24, seeds 3101/3102;
- N6D Diffusion final nodes, seeds 4201/4202;
- N6F u4000 nodes.

Also test invalid directory traversal, malformed labels, an absent node, duplicate registrations, wrong policy/update metadata, missing matrix hash and modified matrix content.

Add a CPU-only integration fixture that loads the real matrix schema and reaches all twelve comparisons. A unit test that replaces the label with an invented simpler shape is insufficient.

## 6. P1 — Make final PF-4 acceptance strict

**Owner:** analysis implementation agent.  
**Files:** scripts/pf4_n7_matrix.py; reuse validated helpers from PF-2 where practical, without introducing a new analysis framework.

Current state_map silently skips missing traces and overwrites duplicate reset seeds. compare intersects available states, drops mismatched states, and can still return status=ok. Completion currently trusts gate-derived expected counts. Holm uses the number of available p-values, which can silently shrink a frozen family.

### Final-mode acceptance

For each of the ten distinct model cells used by the matrix:
- Require its registered 150 jobs and matching committed identities.
- Verify unique record keys and reset seeds.
- Recompute and reconcile observed/valid/success counts with the gate.
- Resolve the exact frozen checkpoint and receipt identity.
- Require all trace files and all declared state components.
- Compare recorded initial states for all 150 resets, not an opportunistic subset.
- Report that equality concerns recorded pose components; do not claim full velocity/state identity.
- Require consistent initial-success/valid masks. Unexpected differences must fail or produce an explicit unresolved result, not silently reduce the analyzed set.
- Audit arrays for N7 using the corrected existing later-path audit. Preserve its sampled/full coverage labels.

For the current data the expected common valid count is 148 per comparison. It is a check against actual records, not a value to force by deletion.

In final mode, require:
- exactly 12 declared comparisons;
- family sizes exactly 8 and 4;
- no incomplete cell, dropped unknown state or zero-pair “ok” row;
- matrix checksum and original freeze provenance preserved.

If anything is missing, exit nonzero with a diagnostic file. Do not publish a partially reduced family as the final report. An exploratory partial mode, if retained, must use separate outputs and cannot satisfy final acceptance.

Remove the unused trace-limit behavior or implement and label it correctly. The current implementation reads all states while a positive flag changes only the coverage text. Default final acceptance should require the complete recorded-state check.

### Multiplicity

Honor the frozen families. Holm adjustment must use the registered family size, not whatever survived filtering. Do not mix the two families or change them after inspecting outcomes.

Separate pointwise confidence intervals from Holm-adjusted p-values. Do not imply the pointwise intervals are simultaneous intervals across the entire matrix.

## 7. P1 — Build a new completed evidence package

**Owner:** evidence analyst.  
**Dependencies:** both P0 fixes and strict acceptance tests pass.

Create reports/post_n7_final_v4_<timestamp>/ with:
- pf1/: final ledger, N6F/N7 acceptance, label conflicts and asset inventory;
- pf2/: N6D–N6F paired contrast regenerated with correct interval alpha;
- pf3/: existing audit plus explicit N7 coverage and hash-check status;
- pf4/: original frozen matrix copied byte-for-byte, twelve comparisons and pairing audit;
- INDEX.md, SOURCE_HASHES.json, METHOD_CORRECTIONS.md, TEST_EVIDENCE.md.

Preserve v2, v3 and .runtime rehearsals. If an old package needs a superseded notice, assign that small write explicitly to its owner. Do not overwrite its measurements.

The v4 index must distinguish:
- raw observations unchanged;
- interval endpoints corrected;
- added N7 paired analysis;
- corrected software labels or metadata interpretation;
- remaining limitations.

Use the existing project's documented Python environment and CPU-only analysis entrypoints. No GPU training or evaluation is needed to complete these work packages.

Do not run --freeze against completed N7. Copy the original matrix, verify its full-byte hash and content hash, and record the source. Preserve the 00:09:37 freeze timestamp and its “zero outcomes present” record.

## 8. P2 — Scientific interpretation after the final matched analysis

### Questions to answer

1. On the shared 86000–86149 resets, do the particular ACT checkpoints outperform the particular Diffusion checkpoints under the frozen families?
2. How does the 4000-update Diffusion recipe alter that comparison?
3. Does the ACT 24-versus-8 demonstration pattern persist on this window?
4. How much does the narrative differ from the separate 87000-window N6E measurement?
5. Which explanations remain unresolved despite matched resets?

### Required boundaries

- Same reset does not mean same training initialization or policy-side random draws.
- N7 ACT has two training runs per dose; N6D/F Diffusion also has two. Twelve cross-pairings are not twelve independent architecture replications.
- The 1000-versus-4000 family is budget-mismatched and must remain separate.
- Training recipes differ in more than architecture; do not write a pure architecture ranking.
- The reset window is development data already inspected by N6D/F.
- High n for episodes improves fixed-model measurement; it does not eliminate training/data-cohort uncertainty.
- Summing batched wall_s duplicates batch time; do not publish speedups from that sum.
- Historical pretrained Diffusion results and newly trained Diffusion students concern different learned policies. They should not be presented as a direct contradiction.

A frozen-model contrast can be significant without establishing a broad model-family conclusion. An insignificant contrast is not equivalence.

### Deliverables

- FINAL_SYNTHESIS.md
- CLAIMS_AND_LIMITATIONS.md
- COMPLETE_STAGE_TABLE.csv
- One figure showing every frozen model-pair effect, with family labels and correctly identified intervals.
- One table comparing N7 and N6E as separate windows, without pooling.
- A clear recommendation: phase closure or one specifically motivated new research question.

## 9. P2 — Update publication and software evidence

**Manuscript owner:** create a new English edition; preserve the September 17 manuscript.

Include N1–N7 as a sequence of development diagnostics, not a retrospectively unified preregistered experiment. Use final v4 outputs, not outdated rehearsal intervals. Explain the heterogeneous N6F improvement, matched N7 comparison and limited training replication.

The paper should separate:
- historical spatial characterization;
- same-data student diagnostics;
- later training-schedule intervention;
- execution and evaluator limitations.

Do not turn this project into a methods paper merely by renaming the workflow. The empirical contribution must be precise and positioned against prior work.

**Copyright-material owner:** if separately assigned, update actual software capabilities and verification evidence. Do not equate a statistical advantage with a software ownership claim. Scientific reporting corrections do not require a new product version by themselves.

## 10. Optional later research — not part of this execution scope

Default after v4: close the diagnostic phase and prepare the empirical deliverable. No automatic N8 or additional training.

If the user chooses to continue scientifically, the planner should select one question:
- independently collected demonstration cohorts, to address data-realization uncertainty;
- controlled training-schedule comparison with matched exposure, to separate duration and schedule;
- a narrowly defined representation or recovery intervention motivated by failure traces;
- fresh confirmation on new reset seeds after the method is frozen.

Do not launch the previous 18/24-model designs merely because they exist. Their scope must be reconsidered against the completed N7 results, current compute budget and intended contribution.

## 11. Multi-Agent ownership

| Role | Owns | Must not do |
|---|---|---|
| Planner (this conversation) | This dated plan, source review and decision boundaries | Implement fixes, edit experiment state or start runs |
| Analysis implementation agent | PF helpers, PF-4 and scoped tests after claiming paths | Change raw data or refreeze the contrast matrix |
| Evidence analyst | New v4 package and numerical reconciliation | Silently pool windows or drop model comparisons |
| Existing operator | Runtime identity checks and any already authorized runtime maintenance | Rerun COMPLETE N7 solely to fix its report |
| Manuscript agent | New English paper from accepted v4 evidence | Cite defective confidence claims as final results |

Several runtime files were being edited around 14:10 during this review. Confirm current ownership even though no project lock was observed. Do not edit the operator's launcher or monitor files as part of this reporting task.

Use one owner per file set and a small handoff record with identity, paths, dependencies, source hashes, completion evidence and next owner. Do not introduce another global coordinator.

## 12. Acceptance and stop conditions

- [ ] N6F and N7 completion accepted without rerunning them.
- [ ] Confidence alpha is correctly allocated and recorded.
- [ ] Correct standard-error scaling remains intact.
- [ ] Real frozen paths resolve all ten cells and twelve comparisons.
- [ ] No silent duplicate overwrite, missing-trace skip or reduced final family.
- [ ] All recorded initial states and validity masks checked.
- [ ] Original matrix bytes/hash/provenance retained.
- [ ] PF-2 conservative endpoints regenerated.
- [ ] N7 included in final ledger and audit coverage.
- [ ] Checkpoint presence versus binary hashing accurately labeled.
- [ ] All method corrections traceable from v3 to v4.
- [ ] Final paper uses accepted outputs and preserves scientific limits.
- [ ] No new experiment was started as a side effect.

If a required asset or state correspondence is missing, stop the affected analysis branch and report it. Do not edit evidence to make it pass.

## 13. Local references

- [Executor checklist](EXECUTOR_TASKS.md)
- [Review evidence snapshot](REVIEW_EVIDENCE.json)
- [Existing v3 package](../../reports/post_n6f_final_v3_20260920/INDEX.md)
- [Frozen twelve-comparison matrix](../../reports/post_n6f_final_v3_20260920/pf4/N7_CONTRAST_MATRIX.json)
- [Prior plan](../20260919_n6f_complete_n7_ready/NEXT_TASK_PLAN.md)

Review scope: source inspection, terminal/gate/report review and deterministic parser reproduction. No PF script was executed, no simulation was replayed, and no implementation was changed by this planner.

