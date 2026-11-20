# Next Task Plan: Complete the N8B Recipe Pairs and Repair Pending Analysis Integration

Date: 2026-09-21, morning review.
Project root: C:/Users/28389/Desktop/doastraforgpt.
Author role: planning and read-only review. The execution team retains code and runtime ownership.

## 1. Current decision

N8B1000 has completed. N8B4000 has started through the existing chain. The previous pause/resume instructions are now historical and must not be executed again.

The next work has two parallel tracks:
1. The current operator completes the already authorized 4000-update scope without changing its protocol.
2. The analysis owner fixes the outstanding power-argument and report-routing defects, then prepares complete, paired reporting.

No new training stage is proposed. The default after N8 is evidence acceptance, scientific synthesis and publication preparation.

## 2. Evidence cutoff and status

The initial read was at approximately 2026-09-21 09:44 China time. Runtime progress will advance; re-read receipts before any control action.

| Component | State at review | Evidence |
|---|---|---|
| N7 | COMPLETE | Existing v4 matched comparison remains the accepted prior package |
| N8A | COMPLETE | 1000 updates with schedule horizon 4000: 9/148 and 5/148 |
| N8B1000 | COMPLETE | All 8 nodes, four trainings and four evaluations |
| N8B4000 | RUNNING | First training: train_b_d24_4301_r4000; 270/4000 updates at the first snapshot |
| Analysis interface fix | Pending | The old positional power call remains in the source |
| Distinct PF-2 output routing | Pending | Existing calls still target the same stage directory and filenames |
| Full new recipe-effect analysis | Not yet possible | No completed new 1000/4000 model pair at the initial cutoff |

N8B1000 finished at 2026-09-21 01:40:45 UTC, or 09:40:45 China time. Its recorded active time is 22879.2 seconds, about 6.36 hours within the nine-hour budget.

The project lock points to runs/n8b_replicate_4000u_b10, coordinator PID 49832. A fresh heartbeat supports activity, but this planner has not independently verified the process creation time. The operator must use normal identity checks before runtime actions.

No STOP file was observed during this read. Do not clear markers, restart the chain, or treat the previous pause as still requiring intervention.

## 3. New complete 1000-update results

| New optimizer seed | Successes | Valid | Planned/observed |
|---|---:|---:|---:|
| 4301 | 6 | 148 | 150/150 |
| 4302 | 4 | 148 | 150/150 |
| 4303 | 4 | 148 | 150/150 |
| 4304 | 5 | 148 | 150/150 |

All four gates are PASS. The descriptive average success rate is 3.21%; individual rates range from 2.70% to 4.05%. There are four trained models, not 592 independent training replications.

The new results reproduce weak home competence under this particular 1000-update recipe on the reused development window. They do not demonstrate an architectural ceiling, adequate training, or a result at unseen spatial positions.

The earlier N6D d24 models were both 4/148. Keep those two development runs separate from the four added seeds in the primary replication report. A six-model descriptive plot can be secondary and must show the two blocks.

The new four-model 4000-update results are still missing. Do not infer their outcomes from N6F's two older models or from current training loss.

## 4. What changed, and what did not

### Newly completed
- The previously partial 4302 evaluation.
- The 4303/4304 1000-update training and evaluation cells.
- Automatic transition into the registered 4000-update branch.

### Still pending from the prior plan
- Correct the actual target-power argument in PF-2.
- Make the Markdown target match JSON metadata.
- Isolate each PF-2 contrast's outputs.
- Regenerate affected N8A sensitivity tables.
- Complete the three-arm D/S/F interpretation.
- Analyze all four new same-seed recipe pairs after both lengths finish.

Do not mark an item implemented merely because it appeared in a planning document. The reviewed pf2_paired.py and pf_evidence.py hashes match the previously inspected versions.

## 5. Task A0 — Protect runtime ownership and finish the registered scope

Owner: the existing N8 execution Agent.

The 4000-update branch uses seeds 4301–4304, d24, 150 home evaluations per model, batch 10, a 12-hour cumulative cap and the already frozen reset window.

Required actions:
- Continue the current run through its existing owner and entrypoint.
- Preserve all initial/final checkpoints, processors, manifests, logs, episode records and traces needed for paired reporting.
- Do not restart the completed 1000-update branch.
- Do not change the optimizer, schedule, seed list, episode count or success predicate mid-run.
- On pause, budget stop or failure, retain the exact partial state and use established recovery. Do not replace a failed seed.
- Do not append N9 or a longer training recipe to the chain.

Deliver OPERATOR_HANDOFF.md with actual owner, terminal state, node counts, source identities, retained assets and any recovery history.

The planner does not operate the GPU. Current authorization remains with the operator; do not ask the user to repeat an unchanged authorization merely because a new planning document exists.

## 6. Task A1 — Fix the pending PF-2 argument-binding defect

Owner: analysis implementation Agent.
Files: scripts/pf2_paired.py; a narrow API guard in scripts/pf_evidence.py; focused tests.

The helper signature is:

    discordance_sensitivity(n, target_power=0.8, alpha=0.05, loss_rates=...)

The caller remains:

    ev.discordance_sensitivity(n, loss / n if n else 0.0)

This binds the observed loss fraction to target_power. The existing N8A JSON consequently contains targets 0.02027027 and 0.02702703 while the Markdown heading says 0.8.

Required changes:
1. Use explicit keyword arguments for target_power, alpha and loss_rates.
2. Keep observed discordance and assumed nuisance parameters separate.
3. Consider keyword-only parameters after n, updating every caller and test.
4. Render the displayed power and alpha from returned metadata.
5. Validate finite parameter ranges and do not call a loss-side rejection threshold an improvement threshold.
6. Retain the repaired paired trinomial model; this is a call-site integration defect, not a reason to rewrite its mathematics.

Independent fixture:
For n=148, zero reverse discordance and exact two-sided McNemar alpha=0.05, rejection requires at least six gains. At true gain probability 0.015, power is approximately 0.02485436. On the current 0.001 grid, 0.053 is the first value reaching 80%, with power approximately 0.80153384.

Required tests:
- Run an end-to-end caller → JSON → Markdown fixture with real N8A count shapes.
- Assert target_power is 0.8 everywhere.
- Validate the zero-loss case with an independently calculated binomial tail.
- Restore the positional call as a mutation and confirm test failure.
- Confirm counts, risk differences, interval estimates and exact p-values are unchanged by this interface correction.

Do not rerun a robot evaluation to repair a reporting argument.

## 7. Task A2 — Give each analysis a stable output identity

Owner: analysis implementation Agent, coordinated with the launcher owner.

Current N8A and N8B PF-2 wrappers point to reports/post_n8_final. Both write fixed filenames under pf2. Since the N8A output now exists, a later analysis will be refused by the write-once guard.

Use explicit destinations in one new dated package:
- pf2/schedule_S_minus_D/
- pf2/duration_F_minus_S/
- pf2/combined_reference/
- pf2/new4_within_seed_recipe/

Use existing --out support or a small contrast-ID option. Do not use --overwrite, remove old files, or replace the global evidence framework.

Update the index to link every declared output. Test:
- distinct contrasts coexist;
- writing the second contrast leaves the first hashes unchanged;
- repeating the same output identity is refused;
- index links resolve;
- no path escapes the project.

Do not edit the active run's launcher generator or frozen dependencies just to improve convenience. An analyst can use approved explicit output arguments while a separately scoped wrapper update waits for ownership clearance.

## 8. Task A3 — Accept the complete 1000-update block and prepare the pair ledger

Owner: evidence analyst; CPU-only, in a new reports directory.

Verify all four completed cells against:
- the registered jobs, checkpoint identity and source membership;
- unique keys and reset seeds;
- observed count 150 and actual valid masks;
- gate counts and recorded outcomes;
- trace availability and stated verification scope.

Do not manually enforce 148 by deleting observations. It is the current observed count and must follow from the same initial-success rule.

Create a per-seed pair ledger now:

| Seed | 1000-update cell | 4000-update cell | Pair status |
|---|---|---|---|
| 4301 | COMPLETE | running/not complete at cutoff | NOT READY |
| 4302 | COMPLETE | pending at cutoff | NOT READY |
| 4303 | COMPLETE | pending at cutoff | NOT READY |
| 4304 | COMPLETE | pending at cutoff | NOT READY |

Refresh this table from receipts as execution advances. Do not infer status from filename alone. Final paired reporting requires every registered pair; individual complete cells may be reported descriptively with their incomplete pair status.

## 9. Task A4 — Complete existing D/S/F analysis without new GPU work

Owner: analyst after A1/A2.

Already completed:
- D: updates 1000 / cosine horizon 1000; 4/148, 4/148.
- S: updates 1000 / cosine horizon 4000; 9/148, 5/148.
- F: updates 4000 / cosine horizon 4000; 6/148, 18/148.

Analyze S−D and F−S for each old seed; retain F−D as the historical combined reference. Verify frozen recipes and common valid sets.

Check (F−D)=(S−D)+(F−S) on the same case set. This arithmetic decomposition is not proof of a general causal mechanism or a full schedule-by-duration interaction.

Preserve the fact that the analysis details were refined after outcomes were observed. Do not refreeze a design or label it externally preregistered.

Complete recorded-state comparison where feasible, or state the actual sampled coverage. The currently published N8A audit compares only 12 initial poses per model and does not verify policy-noise equality.

Deliver the corrected N8A report, three-arm counts/contrasts and a method-correction note. Old power tables remain preserved but marked superseded for that purpose.

## 10. Task A5 — Analyze the four new recipe pairs after completion

Owner: analyst.
Dependencies: both N8B branches fully accepted and A1/A2 complete.

Primary new replication analysis:
- Pair 1000 and 4000 checkpoints within each of seeds 4301–4304.
- Match recorded home initial-state components and valid masks.
- Report every seed's successes, discordance counts, paired difference and properly named interval.
- Summarize the four model-level differences using mean, median, sample spread, range and sign count.
- Keep old 4201/4202 outcomes as a distinct development block.

The change remains update-count plus schedule-horizon coupling. Schedule isolation has only been tested on two old seeds. Four new optimizer seeds do not add independent demonstration cohorts or an untouched evaluation set.

If per-checkpoint McNemar tests are reported, use the declared four-comparison family and preserve its analysis-timing disclosure. Do not interpret them as a population-level test across training runs.

Complete the frozen sixteen-comparison N8B matrix separately, without altering its bytes or family definitions. Its new-versus-old checkpoint comparisons describe heterogeneity at a fixed recipe length; they are not sixteen independent replications or the primary estimate of the recipe effect.

Final mode refuses an incomplete family. Provisional analysis must be separately labeled and must not masquerade as a final summary.

## 11. Decision rules after all pairs are available

| Pattern | Interpretation | Next step |
|---|---|---|
| Consistent improvement across the four new seeds | Support for this coupled recipe on the measured development cases | Write the bounded finding; consider fresh-reset confirmation only under a new scope |
| Mixed or small differences | Effect is heterogeneous or unresolved at available precision | Report all models and stop automatic expansion |
| A contract/identity failure | Affected comparison lacks required support | Identify minimum repair, not a blanket rerun |
| A stage cannot finish within its authorized scope | Replication remains incomplete | Preserve results and report the missing work honestly |

All-positive signs alone are not proof of a population-level effect. Mixed signs do not logically prove the average effect is zero. Report the magnitude and limitations instead of using a binary sign rule to force a conclusion.

Default after this phase is closure, not automatic N9.

## 12. Manuscript and software handoff

Once analysis is accepted, create a new English paper edition. The currently available September 17 paper predates the N6–N8 diagnostics.

Separate:
- historical spatial checkpoint results;
- student data/coverage diagnostics;
- N7's matched learned-recipe comparison;
- schedule isolation on two old seeds;
- four-new-seed replication of the coupled recipe intervention.

Do not aggregate every historical run into one headline rate or claim universal model-family superiority. Preserve the reused development window and limited training/data replication.

Copyright work remains with its designated owner and concerns implemented software, not whether the intervention won.

Suggested deliverables:
- STATUS_AND_SCOPE.json
- COMPLETED_1000_BLOCK.csv
- PAIR_COMPLETENESS.csv
- METHOD_CORRECTIONS.md
- TEST_EVIDENCE.md
- SOURCE_HASHES.json
- separate PF-2 contrast leaves
- frozen PF-4 matrix and final outputs
- RUN_LEVEL_SUMMARY.csv
- FINAL_SYNTHESIS.md
- CLAIMS_AND_LIMITATIONS.md
- INDEX.md and OPERATOR_HANDOFF.md

## 13. Multi-Agent constraints

- Planner: this dated planning package only.
- Operator: current authorized 4000-update branch and recovery.
- Analysis implementation Agent: scoped API/report routing changes after claiming files.
- Analyst: immutable new outputs; raw runs remain read-only.
- Manuscript Agent: new English version after evidence acceptance.

Before edits, inspect the active manifest's code dependencies and agree ownership. Analysis changes may proceed in parallel only if they cannot affect the running campaign or another Agent's files.

No clearing locks, no unrelated cleanup, no hot training changes, no duplicate coordinators. No external publication or new experiment is authorized by this document.

## 14. Acceptance checklist

- [ ] N8B1000 is recognized as complete; no obsolete resume action is taken.
- [ ] N8B4000 owner and cumulative budget remain unchanged.
- [ ] The power-target argument is fixed at the actual caller and tested end to end.
- [ ] Report metadata and prose agree.
- [ ] Distinct contrasts cannot overwrite/collide.
- [ ] Four complete pairs are required for the final replication summary.
- [ ] All failed or incomplete cells remain visible.
- [ ] Old two seeds and new four seeds are distinguished.
- [ ] Same-seed recipe and cross-seed heterogeneity analyses remain separate.
- [ ] Final manuscript uses corrected final artifacts.
- [ ] No unrequested additional training starts.

Review scope: targeted code, configs/manifests, terminal and gate inspection. No runtime controls, simulation replay, model rehash or execution of analysis scripts was performed by this planner.
