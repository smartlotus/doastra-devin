# Next Research and Execution Plan: Close N8 Schedule and Replication Evidence

Date: 2026-09-20, evening review  
Project: C:/Users/28389/Desktop/doastraforgpt  
Role: planning only. The existing execution Agent retains the active GPU campaign and chain.  
This plan authorizes no new run, pause, resume, code mutation, or budget extension.

## 1. Decision

The reporting repairs and N7 matched comparison are complete in the v4 package. Do not repeat those fixes or rerun N7.

N8A has completed. N8B-1000 is running, with N8B-4000 registered as the next step in the already armed chain. The next objective is to turn these specific experiments into a coherent schedule/recipe analysis and a defensible training-run replication report.

Default after the authorized N8 chain: **offline verification, synthesis and a new English manuscript**, not automatic N9 or a larger matrix.

## 2. Current evidence and actual execution

### 2.1 Accepted progress from the previous plan

The v4 evidence package is reports/post_n7_final_v4_20260920_160235.

Its method-correction record and code implement:
- correct paired standard-error scaling;
- explicit Wald and conservative interval labels;
- component alpha=0.025 for the conservative 95% contrast construction;
- repaired PF-4 real-path parsing;
- comparison-level budget labels, rather than a cached cell label;
- the frozen N7 twelve-comparison matrix and full outputs.

All twelve N7 fixed-checkpoint comparisons favor ACT on the shared development resets and survive their respective Holm families in that report. This remains a recipe/checkpoint result, not pure architecture superiority. Do not pool the separate N6E window or cite old v2/v3 intervals.

### 2.2 New three-arm schedule evidence

Same d24 demonstration membership, optimizer seeds 4201/4202, home reset window 86000–86149:

| Symbol | Run | Updates executed | Cosine schedule horizon | Seed 4201 | Seed 4202 |
|---|---|---:|---:|---:|---:|
| D | n6d_highpower_b10 / d24 | 1000 | 1000 | 4/148 | 4/148 |
| S | n8a_schedule_isolated_b10 | 1000 | 4000 | 9/148 | 5/148 |
| F | n6f_d4000_b10 | 4000 | 4000 | 6/148 | 18/148 |

N8A is COMPLETE at 2026-09-20 12:34:24 UTC, or 20:34 China time. Both training and both 150-record evaluation nodes completed; recorded active time is about 11064.6 seconds.

Descriptive risk-difference arithmetic:
- Schedule change S−D: +5/148 (+3.38 pp), +1/148 (+0.68 pp).
- Additional updates at schedule horizon 4000, F−S: −3/148 (−2.03 pp), +13/148 (+8.78 pp).
- Combined recipe change F−D: +2/148 (+1.35 pp), +14/148 (+9.46 pp).

These marginal differences are not final paired tests. Obtain discordant counts and verify recorded initial-state correspondence before inferential reporting.

The two runs react differently. The data do not support “the scheduler alone explains everything” or “extra updates always help.”

### 2.3 Active replication scope

N8B uses new optimizer seeds 4301–4304 at both recipe lengths:
- 1000 updates, schedule_updates=null, resolved horizon 1000;
- 4000 updates, schedule_updates=null, resolved horizon 4000.

The existing chain is N7 → N8A → N8B1000 → N8B4000. N7 and N8A are already complete.

At the first review snapshot, N8B1000 was running its first evaluation, eval_i_d24_4301_r1000; the first training had completed. N8B4000 had not completed. Consult the attached snapshot and fresh runtime receipts before action.

Authorized registered caps remain:
- N8A: 5 cumulative hours;
- N8B1000: 9 cumulative hours;
- N8B4000: 12 cumulative hours.

Do not change those caps, seeds, matrices or runtime code as a side effect of this plan. Existing operator authorization remains with that operator.

## 3. Research interpretation to preserve

The new four-seed comparison replicates the **coupled update-count and schedule recipe effect**. It does not independently replicate schedule isolation, because the stretched-1000 arm exists only for seeds 4201/4202.

The four new seeds improve evidence about initialization/optimization variability conditional on this fixed dataset and evaluation window. They are not independently generated demonstration cohorts or a new task.

Use the four new within-seed differences as the main new replication summary. Show the original two differences as development history; a six-seed pooled descriptive summary may be secondary and labeled as adaptively extended after inspecting the original runs.

The sixteen new-versus-old checkpoint comparisons in the frozen N8B matrix are supplementary heterogeneity measurements, not sixteen independent training repetitions and not an estimate of the causal recipe effect.

The home window has been reused throughout development. None of this establishes untouched confirmation, performance at new goal positions, or general model-family superiority.

## 4. Immediate optimization: prevent PF-2 output collisions

### Finding

Both existing analysis wrappers pass the same --package reports/post_n8_final:
- the N8A schedule-isolation PF-2 launcher
- the N8B within-seed PF-2 launcher

The exact launcher paths are preserved in REVIEW_EVIDENCE.json under source_hashes. PF-2 writes to the same pf2 stage directory and the same paired_budget_contrasts.csv and paired_validity_audit.json names. The write-once guard will correctly refuse the second analysis; using --overwrite would destroy provenance.

This is an output-routing issue, not a reason to rerun any model.

### Required change

Assign stable contrast IDs and separate output subdirectories:
- pf2/schedule_S_minus_D/
- pf2/duration_F_minus_S/
- pf2/recipe_F_minus_D_reference/
- pf2/replication_new4_recipe/

Use the existing explicit --out support or a narrowly scoped contrast subdirectory option. Do not build another orchestration framework.

Create a package index that explicitly links these four leaves and PF-1/PF-3/PF-4. The present automatic index assumes fixed stage paths; verify nested results appear rather than silently omitting them.

Required routing tests: two distinct contrasts can be written sequentially without changing the first contrast's hashes; repeating the same contrast in the same directory is refused; the index resolves every leaf; and no output path escapes the project. Do not modify the live chain's shared launcher generator while the execution owner is using it. An analyst can use documented explicit output arguments now; install wrapper changes only after an ownership-safe handoff.

## 5. Work package W0 — Preserve current execution and completed artifacts

**Owner:** existing runtime operator.

- Finish only the registered N8B1000/N8B4000 scope.
- Preserve STOP behavior, project lock, child identities, full-count gates and cumulative budgets.
- Do not launch another copy from a second Agent.
- Preserve D/S/F models, processors, manifests, initial checkpoints if retained, and N8B initial/final checkpoints, logs and evaluations.
- Do not delete the first 1000-update logs while schedule-prefix comparisons remain unresolved.
- If the chain pauses/fails, preserve its state and return the exact blocker. Do not relabel a partial scope complete.

**Deliverable:** OPERATOR_HANDOFF.md listing actual owner, run identities, node completion, repairs, residual budget and assets retained.

The planner is not the operator and will not launch, stop or repair this chain.

## 6. Work package W1 — Verify the implemented schedule intervention

**Owner:** analysis/audit Agent, initially read-only and CPU-only.

Relevant code:
- scripts/n6_diffusion.py: schedule_denominator and lr_multiplier.
- scripts/n6f_train_eval.py: schema pins and recipe construction.
- configs/n8a_schedule_isolated.json.
- configs/n8b_replicate_1000u.json and n8b_replicate_4000u.json.

Resolve the schedule horizon from frozen recipes, using updates only when schedule_updates is null/absent. Do not read a mutable config as the authoritative historical recipe.

Required checks:
1. D is 1000/1000, S is 1000/4000, F is 4000/4000.
2. Learning-rate multipliers match the intended warmup/cosine path at boundary and intermediate steps.
3. S and F have the same registered schedule values through update 1000.
4. Data IDs, statistics, optimizer parameters, observation/action layout and inference settings match within the intended contrasts.
5. Document code-version changes; isolate the semantic schedule change from unrelated behavior.
6. Compare initial model receipt hashes, sampler batch hashes and early logged losses where available. If F lacks a step-1000 checkpoint, do not claim direct bitwise model-state equality at that step.
7. No new GPU replay is needed merely to compare registered recipes and existing logs.

**Outputs:** SCHEDULE_CONTRACT.json, RECIPE_DIFFERENCES.csv and SCHEDULE_AUDIT.md.

**Gate:** evidence supports the intended factors, or the contrast is relabeled with the additional differences actually found. Do not force a “pure” intervention label from updates/schedule_updates alone.

## 7. Work package W2 — Analyze the D/S/F three-arm path

**Owner:** evidence analyst.  
**Dependencies:** W1 and complete D/S/F cells, which are already present.

Use the corrected PF-2 implementation. Exact raw labels differ by run; resolve them through manifests rather than hard-coded positional token parsing.

Required contrasts, separately for 4201 and 4202:
- S−D: schedule change at fixed 1000 updates.
- F−S: additional updates under the same 4000-step schedule parameterization.
- F−D: retain the earlier combined result as a reference.

Match all registered environment seeds and audit recorded initial-state fields and valid masks. Report both paired count tables and individual checkpoint rates.

For the newly assembled mechanism analysis, treat the four S−D/F−S seed-specific tests as one clearly labeled exploratory family if formal p-values are reported. Keep the historical F−D result's original analysis provenance; do not create an independent “replication” by counting it again.

The four-test family is specified after N8A outcomes were observed. Call it a post-development analysis clarification, not preregistration. Report all contrasts irrespective of direction.

### Decomposition check

On the same matched valid case set:
(F−D) = (S−D) + (F−S).

Use this as a numerical consistency check. This identity of measured mean differences does not identify a general causal mediation model, prove training-trajectory equality, or estimate a full schedule-by-duration interaction.

**Outputs:** THREE_ARM_COUNTS.csv, THREE_ARM_CONTRASTS.csv, THREE_ARM_INTERPRETATION.md and a two-panel figure with both optimizer runs.

**Acceptance:** no pooled “scheduler fixed the model” claim; raw masks and contrast identity agree; intervals and multiplicity families are accurately named.

## 8. Work package W3 — Freeze the new replication reporting rules before completion

**Owner:** planner/analyst, no runtime changes.

The same-seed N8B recipe contrasts were already declared. Write a dated analysis specification now without changing those endpoints, seeds or the existing sixteen-comparison matrix.

Primary new summary:
- Four within-seed differences, seeds 4301–4304, 4000-recipe minus 1000-recipe.
- Per-seed successes/valid, discordance counts, effect and correctly named intervals.
- Mean, median, sample standard deviation, minimum, maximum and sign count of the four trained-model differences.

Do not treat 4×148 paired episodes as 592 independent trained models. Training-run replication is four. With so few training runs, report the individual differences prominently and do not promise a precise population-level interval.

If the four per-model McNemar tests are reported, declare their family of four with Holm treatment and state when the analysis clarification was recorded. These tests concern fixed checkpoints on the development resets; they are not the main evidence for a population of training outcomes.

Zero-crossing of some differences does not logically prove that an average effect is absent. All-positive differences do not automatically prove a population-level effect either. Replace binary “all signs agree or the hypothesis fails” wording with effect, heterogeneity and uncertainty.

Keep the original 4201/4202 results as a separate development block; an all-six plot may be provided with that distinction.

No added sample size, seed replacement or altered stopping rule after observing early N8B outcomes.

## 9. Work package W4 — Produce final within-seed and cross-seed packages

**Owner:** evidence analyst.  
**Dependency:** both N8B stages finish at their declared counts.

### Within-seed contrasts

Use the four primary pairs above. Reject duplicate/missing jobs, incomplete cells, changed validity masks or unresolved state correspondence. Preserve any failure rather than silently dropping its seed.

### Frozen supplementary matrix

Original file:
reports/n8b_frozen_design_20260920/pf4/N8B_CONTRAST_MATRIX.json.

It has sixteen comparisons:
- Eight new-1000 versus old-1000 checkpoint comparisons.
- Eight new-4000 versus old-4000 comparisons.

Preserve the original bytes, self-hash, timestamp and zero-outcome-at-freeze evidence. Do not --freeze again. Report every comparison and its declared Holm family.

These measure variation between checkpoint realizations at the same recipe length. Do not present a count of significant cross-seed contrasts as a variance estimator or as an architecture result.

### Checks

- Each model has 150 planned records; valid count is established from its actual records, not forced to 148.
- Each declared family is complete before final reporting.
- N8A and old N6D/F are not silently counted as new independent training.
- Timing from batched rows is not summed as serial elapsed time.
- The final package includes all started, failed, paused and complete run identities with their correct scope.

**Outputs:** WITHIN_SEED_REPLICATION.csv, RUN_LEVEL_SUMMARY.csv, N8B supplementary CSV/audit/report and FINAL_REPLICATION_INTERPRETATION.md.

## 10. Work package W5 — Final scientific synthesis and manuscript

**Owner:** manuscript Agent after analyst acceptance.  
**Language:** English. Create a new dated edition and preserve existing manuscripts.

The current paper directory still ends with the September 17 edition. That manuscript cannot represent the N6–N8 additions until updated from final evidence.

Recommended argument:
1. Original spatial evaluation establishes conditional checkpoint behavior.
2. Coverage and small-data diagnostics show limited, variable student competence.
3. N7 gives a matched-reset comparison under explicitly different learned recipes.
4. N8A separates one schedule intervention from a duration change on the original two seeds.
5. N8B tests reproducibility of the coupled recipe effect across four new optimizer seeds.
6. Overall evidence is about specific learning/evaluation protocols, not universal architecture ranking or solved spatial generalization.

Required figures:
- Stage map separating exploratory interventions from engineering recovery.
- D/S/F per-seed outcomes and effects.
- Four new within-seed recipe effects, with the old two visually separated.
- An explicit comparison table of datasets, recipe lengths, schedule horizons and evaluation windows.

Do not combine all historical measurements into one headline success rate. Retain failures, method corrections, shared-reset dependence and inference-noise limitations.

Deliver FINAL_SYNTHESIS.md, CLAIMS_AND_LIMITATIONS.md, corrected figures/tables, new manuscript sources and a reviewable PDF if requested as part of the assigned writing scope.

Software/copyright updates remain with their own owner; research success is not an ownership statement.

## 11. Conditional next decision

| Complete N8B outcome | Defensible statement | Recommended decision |
|---|---|---|
| Improvement is consistent and practically substantial across the new runs | The coupled recipe helps these repeated training runs on this development window | Consider one fresh-reset confirmation only if needed for the paper |
| Differences are heterogeneous or small | No simple stable recipe benefit is demonstrated at this precision | Close with the heterogeneous result; no automatic longer training |
| Contract or provenance issue is found | The affected comparison needs qualification | Propose only the minimum corrective work |
| Authorized stage cannot complete | Report the incomplete scope and retained evidence | Do not expand budget or replace seeds without authorization |

Default: close the current diagnostic phase after the authorized chain and final analysis.

Optional fresh-reset study, only under a new approved protocol:
- Freeze all eight new N8B checkpoints, never choose only the best seeds.
- Evaluate both recipes for all four seeds on a new collision-checked home window, 50 initial states per model.
- 8×50=400 episodes; no training; proposed eight-hour cumulative cap after a throughput/storage check.
- This tests transfer to new initial states at home, not spatial extrapolation.
- Do not start it merely because this plan describes it.

No automatic N9, no new architecture, and no return to the old 18/24-model designs without a new scientific decision.

## 12. Agent coordination and safe write scopes

- Planner: this new plans directory only; no runtime ownership.
- Existing operator: current N8 chain, budgets and recovery.
- Analysis implementation Agent: scoped PF output routing, indexing and tests, after file ownership is agreed.
- Analyst: new dated reports package; raw runs are read-only.
- Manuscript Agent: new dated paper directory after evidence acceptance.

Do not hot-edit n6_diffusion.py, n6f_train_eval.py, n6c_batched_eval.py, the chain, shared launcher generator, scripts/run.ps1 or active configs. Analysis-only work may proceed in parallel only when it does not affect frozen dependencies or resource accounting.

Record actual Agent identities, owned files, run identities, verification evidence and next owner. Do not create a second global state machine or duplicate GPU coordinator.

A missing/noisy monitor field is not permission to alter state. Runtime commands in prior docs are not fresh authorization.

## 13. Proposed final artifact structure

reports/post_n8_final_<timestamp>/
- INDEX.md
- SOURCE_HASHES.json
- OPERATOR_HANDOFF.md
- INPUT_AND_RETENTION_INVENTORY.json
- pf1/
- pf2/schedule_S_minus_D/
- pf2/duration_F_minus_S/
- pf2/recipe_F_minus_D_reference/
- pf2/replication_new4_recipe/
- pf3/
- pf4/N8B_CONTRAST_MATRIX.json and final matrix outputs
- RUN_LEVEL_SUMMARY.csv
- FINAL_SYNTHESIS.md
- CLAIMS_AND_LIMITATIONS.md

Use write-once outputs with explicit superseded-version notices. Do not enable --overwrite to work around directory collisions.

## 14. Final acceptance

- [ ] Previously completed v4 fixes are retained, not rewritten unnecessarily.
- [ ] N8A and both N8B scopes are distinguished.
- [ ] Active budgets and operator ownership remain unchanged.
- [ ] PF-2 contrast outputs cannot collide.
- [ ] D/S/F factor labels match frozen recipes and recorded schedules.
- [ ] Four new training seeds are the primary replication unit.
- [ ] Original two seeds are not disguised as independent new confirmation.
- [ ] Frozen sixteen-comparison design is preserved.
- [ ] Same-seed and cross-seed questions are reported separately.
- [ ] No dropped failed seed or incomplete family.
- [ ] Final paper remains bounded to the measured task and recipe.
- [ ] No unrequested experiment starts after the authorized chain.

See EXECUTOR_TASKS.md for the short handoff and REVIEW_EVIDENCE.json for the cutoff and source hashes. This planning review reads code, gates and reports; it does not replay trajectories, execute analysis scripts or certify uncompleted N8B results.



