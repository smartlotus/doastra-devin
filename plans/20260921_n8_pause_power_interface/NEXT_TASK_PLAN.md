# N8 Paused-State Review and Next Execution Plan

Date: 2026-09-21, early morning (China time).
Root: C:/Users/28389/Desktop/doastraforgpt.
Role: planning and read-only review. Implementation and runtime ownership remain with the execution Agents.

## 1. Current decision

Preserve the explicit pause, repair the analysis interface, and complete the offline analysis of existing evidence. Do not repeat N8A, restart the current replication from scratch, or start a new experiment.

This plan supersedes the previous assumption that N8B1000 is continuously running. The user request for planning does not revoke STOP.

## 2. Current state

| Component | Observed state | Reporting status |
|---|---|---|
| N7 | COMPLETE; 600 records | Completed v4 evidence |
| N8A | COMPLETE; two train/evaluation pairs | Results 9/148 and 5/148 |
| N8A PF-2 report | Generated 2026-09-20 22:47 in reports/post_n8_final/pf2 | Primary counts/tests available; power-sensitivity semantics incorrect |
| N8B1000 / 4301 | Training complete, evaluation PASS | 6/148; 150 records |
| N8B1000 / 4302 | Training complete; evaluation 130/150, no gate | Partial, not a final success rate |
| N8B1000 / 4303 and 4304 | Not completed | Required work remains |
| N8B4000 | No completed outputs found | No new within-seed recipe comparison is complete |

Coordinator heartbeat: PAUSED, reason STOP, 2026-09-20 23:44:41 China time.
State: active_since=null, children=[].
Progress: 3/8 nodes complete; two of four trainings and one of four evaluations complete.
Used budget: 11375.4/32400 seconds.

The child heartbeat for the partial 4302 evaluation still says RUNNING. It does not override the coordinator's drained PAUSED state. The chain stopped on STOP at 23:39:10.

The shared STOP payload refers to an older N6F/N8A label. The label is stale; the runtime still treats the marker as a global pause request. Do not clear it because its descriptive label is old.

These are persisted-state observations, not independent OS process certification. Before runtime control the operator must verify actual PID/creation-time identities.

## 3. New scientific evidence

The N8A report compares a 1000-update original schedule against a 1000-update run whose cosine horizon is stretched to 4000.

| Seed | Baseline | Follow-up | Follow-up-only / baseline-only | Risk difference | Exact McNemar p |
|---|---:|---:|---:|---:|---:|
| 4201 | 4/148 | 9/148 | 8/3 | +3.38 pp | 0.2265625 |
| 4202 | 4/148 | 5/148 | 5/4 | +0.68 pp | 1.0 |

Neither comparison establishes a clear effect at conventional significance thresholds. This is not equivalence, and it does not show schedule shape never matters.

The report compares recorded initial poses for only 12 matched pairs per seed. Preserve that sampling limitation or complete the full intended audit. Do not describe this as verified identity of all simulator state components.

One completed new 1000-update model, 4301 at 6/148, is insufficient to characterize the four-seed replication or predict its 4000-update counterpart.

## 4. Priority A: repair the power-sensitivity API integration

Owner: analysis implementation Agent.
Files: scripts/pf2_paired.py; a narrow API guard in scripts/pf_evidence.py; tests/test_pf_evidence.py and focused integration tests.

### Confirmed defect

The helper signature is:

    discordance_sensitivity(n, target_power=0.8, alpha=0.05, loss_rates=...)

The caller passes:

    ev.discordance_sensitivity(n, loss / n if n else 0.0)

The second positional argument therefore replaces target_power.

Recorded targets in the new JSON:
- seed 4201: 3/148 = 0.02027027027027027;
- seed 4202: 4/148 = 0.02702702702702703.

The Markdown heading nevertheless says target power 0.8. The generated sensitivity table answers a roughly 2–2.7% power question while being labeled 80%.

The paired trinomial probability model was already repaired. Do not replace it again. This defect is in argument binding and report metadata.

### Required implementation

1. Call with explicit target_power=0.8 and alpha=0.05 keywords.
2. Pass nuisance assumptions only through loss_rates.
3. Consider making parameters after n keyword-only; update all call sites together.
4. Validate finite target_power and alpha strictly between zero and one.
5. Render settings from actual returned metadata, not hard-coded headings.
6. Keep observed discordance, assumed nuisance rates and desired power in separate fields.
7. Clearly distinguish rejection caused by a loss-side effect from detectability of improvement.
8. Do not use post-observation power to certify a null result.

### Independent numeric test

At n=148 and p_loss=0, exact two-sided McNemar at alpha=0.05 rejects only when at least six gains occur. Power therefore equals P[Binomial(148,p_gain)>=6].

- p_gain=0.015 gives power approximately 0.0248543633990.
- On a 0.001 grid, the first gain rate reaching 0.8 is 0.053, with power approximately 0.8015338440711.

These are validation fixtures under specified assumptions, not experimental findings.

### Acceptance

- Test the real PF-2 caller through JSON and Markdown using the actual 8/3/148 and 5/4/148 fixtures.
- Assert target_power=0.8 throughout.
- Compare the zero-loss result against an independent binomial-tail calculation.
- Restoring the positional call must fail a test.
- Success counts, risk differences, intervals and exact p-values must remain unchanged by this interface fix.
- No GPU execution is required.

## 5. Priority B: preserve and version the affected report

Owner: evidence analyst.

Preserve reports/post_n8_final/pf2. Mark its power table as affected; do not invalidate its raw observations or silently overwrite derived values.

Create a new dated package with METHOD_CORRECTIONS.md recording:
- actual old targets of approximately 2.03% and 2.70%;
- displayed old target of 80%;
- corrected metadata and sensitivity table;
- unchanged primary outcome calculations;
- source/test hashes and verification scope.

Inventory other PF-2 outputs for the same recorded mismatch. Do not assert that every historical report is affected without inspecting its metadata.

The explicit row metadata already exposes the defect; the remediation must reconcile data and prose rather than hide that history.

## 6. Priority C: isolate outputs for each contrast

Owner: analysis implementation Agent, coordinated with the launcher owner.

The N8A and N8B within-seed analysis launchers both use reports/post_n8_final. PF-2 writes the same fixed filenames under pf2, so the existing N8A result will block the later analysis through its write-once guard.

Use distinct destinations:
- pf2/schedule_S_minus_D/
- pf2/duration_F_minus_S/
- pf2/combined_recipe_reference/
- pf2/new4_within_seed_recipe/

Use explicit --out support or a narrow contrast-ID option. Never use --overwrite as the solution.

Update the index to locate every contrast. Test that:
- two analyses coexist;
- the first analysis hashes do not change;
- a repeat into the same destination is refused;
- index links resolve;
- paths remain inside the project.

Do not alter shared runtime/launcher dependencies incidentally. Analysis-only explicit paths can be documented before any generator update is deployed.

## 7. Priority D: handle authorized recovery without losing progress

Owner: existing runtime operator, not the planner.

Leave STOP intact until a clear resume instruction is present in the authorization record. Planning alone is not such an instruction.

On authorized resume:
1. Verify coordinator/child identity, lock ownership and surviving processes.
2. Verify frozen config/code/resources, disk and cumulative budgets through the established entrypoint.
3. Reuse both complete trainings and the PASS 4301 evaluation.
4. Continue 4302 from its 130 committed records.
5. Complete 4303/4304, then proceed to the registered 4000-update branch only within the existing authorized scope.
6. Preserve the pause history and elapsed budget. Do not manually set any completion state.

Budget snapshot: about 5.84 active hours remain in N8B1000.
Remaining planned workload: 320 evaluation episodes and two 1000-update trainings.
Registered cost anchors imply roughly 3.76 hours before headroom; this is only a feasibility estimate. Recompute from fresh receipts/resources before resume. Do not extend the budget automatically.

If resume is not requested, the runtime remains paused while analysis repairs proceed.

## 8. Priority E: complete the offline three-arm interpretation

Owner: analyst after the interface correction.

Already completed endpoints:
- D: updates 1000 / schedule 1000; 4/148 and 4/148.
- S: updates 1000 / schedule 4000; 9/148 and 5/148.
- F: updates 4000 / schedule 4000; 6/148 and 18/148.

Analyze S−D and F−S for both old optimizer seeds, retaining F−D as a historical combined reference. Verify recipes and common valid masks.

On the same valid set, check:

    F−D = (S−D) + (F−S)

This is an arithmetic identity, not a general causal mediation result. The newly assembled mechanism analysis is exploratory because its analysis details were refined after outcomes were observed.

Retain all signs and both models. Shared resets do not establish matched diffusion noise or complete unrecorded simulator state.

Outputs:
THREE_ARM_COUNTS.csv, THREE_ARM_CONTRASTS.csv, SCHEDULE_RECIPE_AUDIT.md and THREE_ARM_INTERPRETATION.md.

## 9. Priority F: prepare, but do not prematurely finalize, replication analysis

Owner: analyst; CPU-only preparation.

The four new within-seed 1000-versus-4000 differences remain the main new replication summary. They require complete pairs for seeds 4301–4304. None is complete at this cutoff.

Create a completeness table containing checkpoint, recipe, planned/committed/valid counts and gate state. Do not extrapolate 4302's partial rate or use only the earliest completed seed as a final estimate.

Preserve the original sixteen-comparison N8B matrix byte-for-byte with its self-hash and freeze provenance. Cross-seed comparisons are supplementary heterogeneity evidence, not sixteen independent training repetitions.

Report four model-level effects with descriptive mean, median, spread and sign count. Do not treat 592 repeated episode pairs as 592 trained models. Any all-six summary must distinguish the original two development runs from the four added optimizer seeds.

Final reporting refuses incomplete scopes. Provisional outputs use explicitly separate paths.

## 10. Roles, boundaries and final outputs

| Role | Owns | Must not do |
|---|---|---|
| Planner | This plan and review evidence | Patch implementations or operate runtime |
| Existing operator | Authorized recovery and registered chain | Clear STOP because a planning file exists |
| Analysis implementation Agent | API binding, metadata rendering, output routing and focused tests | Change training, success criteria or raw observations |
| Evidence analyst | New versioned reports and completeness checks | Quietly drop unfinished seeds or overwrite old evidence |
| Manuscript Agent | New English paper after evidence acceptance | Cite the defective power table as valid |

Claim actual Agent identities and file ownership before edits. Reuse existing coordination. Do not create another global scheduler.

Suggested new report package:
- STATUS_AND_SCOPE.json
- METHOD_CORRECTIONS.md
- API_INTEGRATION_TESTS.md
- SOURCE_HASHES.json
- separate PF-2 contrast directories
- THREE_ARM_INTERPRETATION.md
- REPLICATION_COMPLETENESS.csv
- INDEX.md
- OPERATOR_HANDOFF.md if execution resumes

After authorized execution completes and analysis is accepted, create a new English manuscript edition. Separate historical spatial evidence, N7's matched recipes, two-seed schedule isolation and four-new-seed replication.

Default is closure after that scope. No automatic N9, longer training, additional seeds or new architecture.

## 11. Completion checklist

- [ ] Pause preserved until authorized recovery.
- [ ] target_power explicitly 0.8 throughout code, payload and prose.
- [ ] Real call-path regression test catches the positional-binding error.
- [ ] The 0.015 gain-rate example is not labeled 80%-power.
- [ ] Primary counts and exact tests are unchanged.
- [ ] Distinct contrast outputs cannot collide.
- [ ] Initial-state audit coverage is explicit.
- [ ] Partial and missing replication cells stay visibly incomplete.
- [ ] Historical data and reports remain unchanged.
- [ ] No new experimental scope starts from this handoff.

See EXECUTOR_TASKS.md for the short work order. This planning review inspected code, receipts and report metadata; it did not run simulations, execute the PF analysis scripts, or rehash model binaries.
