# Next Task Plan: Repair the Analysis Layer, Close N6F, and Complete the Matched N7 Comparison

Date: 2026-09-19, late-session review  
Role of this document's author: planning and evidence review only.  
Root: C:/Users/28389/Desktop/doastraforgpt  
Status: execution handoff, not permission for this planner to launch or modify experiments.

## 1. What changed since the previous handoff

N6F is now COMPLETE, with both 4000-update training nodes and both 150-episode evaluation nodes committed. Its terminal finished at 2026-09-19 13:43:57 UTC, or 21:43:57 China time.

The new PF-1/PF-2/PF-3 scripts have been implemented, with visible outputs under .runtime/pf1_rehearsal, pf2_rehearsal and pf3_rehearsal. No final reports/post_n6f_* package was found in this review. The PF-2 rehearsal covers seed 4201 only, so it must not represent the final two-model N6F result.

N7 has a config, chain registration and launch wrappers. Its run directory was not present at the cutoff. The reviewed chain receipt ends with an old-process false failure about missing training PASS gates. That message does not invalidate N6F's COMPLETE terminal. A fixed driver exists on disk, but its existence does not prove a new N7 chain was armed.

The former instruction to wait for N6F is obsolete. The next work is analysis correction and controlled N7 completion, not another training sweep.

## 2. Current results, checked independently at record level

The planner read all 150 baseline and 150 follow-up episode JSON files for each optimizer seed, checked unique reset seeds, home labels and agreement of valid flags, and counted discordant pairs. This did not replay trajectories or rehash model binaries.

| Optimizer seed | N6D: 1000 updates | N6F: 4000 updates | Follow-up only | Baseline only | Both succeed | Both fail | Difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4201 | 4/148 | 6/148 | 5 | 3 | 1 | 139 | +1.35 pp |
| 4202 | 4/148 | 18/148 | 15 | 1 | 3 | 129 | +9.46 pp |

Each cell has 150 recorded resets, with two initially successful resets excluded. The exact two-sided McNemar calculations from those counts are:
- 4201: p=0.7265625.
- 4202: p=0.000518798828125.
- If the two seed-specific tests are treated as one exploratory family, Holm-adjusted values are 0.7265625 and 0.00103759765625.

These are checkpoint-specific, paired-reset development comparisons. Two trained policies are not 296 independently trained models. Formal reporting still needs the updated provenance/initial-state audit and explicit inference-randomness statement.

### Interpretation

The second run shows a substantial improvement under the changed recipe; the first does not show a clear change. A statement that the longer recipe never helped is false. A statement that all undertraining concerns are resolved is also false.

The 4000-update configuration changes both training duration and the cosine schedule denominator. It does not represent the original 1000-update trajectory simply continued. The evaluation window was already examined during development.

The appropriate conclusion is heterogeneous sensitivity to this budget-plus-schedule intervention, with absolute performance still limited. Do not claim an architecture ceiling or a universal training-length effect.

## 3. Priority findings in the new code

### F1 — Incorrect paired standard error and interval label (blocking for statistical publication)

File: scripts/pf_evidence.py, function paired_risk_difference.  
Consumers: scripts/pf2_paired.py, its report strings and CSV fields.  
Tests: tests/test_pf_evidence.py.

Current code computes:
- delta=(g-l)/n;
- var=(g+l-(g-l)^2/n)/n;
- se=sqrt(var).

Here var is the plug-in variance of one paired difference D_i in {-1,0,1}, not the variance of its sample mean. The code omits division by n when calculating the mean's variance. Its standard error is too large by sqrt(n). The docstring calls this a Miettinen interval, but the implemented expression is a normal approximation with the wrong scale.

The test repeats the same expression, so its claim of an independent reference does not protect against this error.

**Numerical diagnostic fixtures, not publication interval recommendations:**
- g=5, l=3, n=148: delta=0.0135135135135; plug-in SE=0.0190786846901.
- The simple corrected normal diagnostic interval is approximately [-0.0238800, 0.0509070], versus the current rehearsal's [-0.441398, 0.468425].
- g=15, l=1, n=148: delta=0.0945945945946; plug-in SE=0.0258843543976.
- Corrected normal diagnostic interval: [0.0438622, 0.1453270].

A correct sample-variance convention may instead use n-1 in the appropriate place. It must be explicitly named and independently tested; do not mix conventions.

For final intervals, select and document a defensible paired-proportion method. Do not rename a Wald interval to a score/exact method. A conservative fallback can construct 97.5% Clopper–Pearson intervals for each of g/n and l/n and subtract their endpoints: [L_gain-U_loss, U_gain-L_loss]. By the union bound this gives at least 95% joint coverage for the contrast under the independent-pair sampling model. This fallback is conservative and must be labeled as such; it is not a Miettinen interval.

Do not report an all-tied sample as proof of zero uncertainty. Keep the point estimate zero, but handle boundary uncertainty using the chosen interval method.

### F2 — Power/MDE model is not the paired-data model (blocking for power claims)

File: scripts/pf_evidence.py, functions power_exact_mcnemar and minimum_detectable_difference.

The current power helper treats gain and loss counts as independent Binomial(n,p) variables. They are mutually exclusive cells within the same n pairs and therefore belong to a multinomial model. The current summation can assign probability to impossible combinations with g+l>n. Tests repeat the same independent-binomial assumption.

The baseline marginal does not determine the reverse-discordance probability; the code's “smallest defensible nuisance value” claim is unjustified.

**Required approach:**
- Remove existing MDE numbers from scientific conclusions until corrected.
- Do not use post-observation MDE to validate a null result or assert sufficient prospective power.
- Either omit MDE entirely from the main result, or implement a valid paired model.
- A valid exact power calculation can condition on M~Binomial(n,q), q=p_gain+p_loss, then G|M~Binomial(M,p_gain/q), and sum probabilities over the rejection set of the exact McNemar test.
- Enforce nonnegative probabilities and p_gain+p_loss<=1; handle q=0.
- Report assumed discordance probabilities and sensitivity, not a unique detectability threshold inferred from one observed marginal.

### F3 — Final pairing acceptance is too permissive

File: scripts/pf2_paired.py.

Issues visible in source:
- indexed() silently retains only the first row for a duplicated reset seed.
- paired_counts() silently intersects sets and skips condition mismatches.
- A row with an inconsistent valid flag is labeled an initial-success exclusion without independently checking why.
- Main acceptance checks gate.verdict but does not itself enforce complete registered key coverage.
- Initial-state exceptions are reported but do not clearly block a clean paired conclusion.
- A run with one analyzed PASS cell can appear non-provisional even if another registered cell is omitted.

**Required behavior:**
Reject duplicates and mismatched identities. In final mode require all registered model cells, complete planned jobs, consistent keys/hashes, expected reset sets and gates. Any intentional partial mode must be clearly separate and label both cell completeness and whole-scope completeness.

For current N6F, compare all 150 baseline/follow-up observed reset states per seed where traces permit. Record exactly which state components were compared. Block a clean paired-state claim if comparisons fail or assets are missing. Do not equate a subset of recorded pose fields with proof of the complete MuJoCo state.

### F4 — Evidence classification and frozen configuration need correction

File: scripts/pf_evidence.py.

- N6F is hard-coded as formal_running even after its COMPLETE terminal.
- Unknown runs default to a completed-scope-looking classification.
- run_config() can read the mutable config_path instead of the embedded identity.config used by older runs.
- code_scope() only hashes a top-level code key; older manifests store identity.code. Empty dictionaries can collapse different versions to the same scope ID.
- The initial campaign is labeled superseded, although its spatial confirmation and expert data remain scientifically relevant.

Separate evidence role from execution state. Derive state from actual terminals/receipts, retain unknown/incomplete states, prefer embedded frozen configs, and explicitly flag fallback to a mutable file. Support both manifest schemas. Do not silently invent a code identity when none is recorded.

### F5 — Several audit/report claims exceed what was checked

Files: scripts/pf3_contract.py and scripts/pf2_paired.py.

- PF-3 checks action magnitudes against a “normalized [-1,1]” description, but recorded action_xy values are physical absolute planar targets after postprocessing. Audit the actual action contract, dtype, shape and finiteness; do not apply an unrelated normalized-space bound.
- The default record limit is a sample audit. Report sampled/total counts; do not say every episode was recomputed when only a subset was checked.
- Constant batch size in records alone does not prove correct queue isolation or sampler behavior.
- PF-2 says different termination times necessarily imply unmatched diffusion noise. The current fixed-slot implementation keeps feeding all slots. Exact RNG correspondence must be investigated from batch order, seeds, warmup/reset, forward-call cadence and draw shapes; do not infer either equality or inequality merely from record-key differences.
- Existing helpers refuse an output directory once any canonical output exists. PF-1, PF-2 and PF-3 cannot safely share the same default output directory as advertised. Use distinct stage subdirectories within a new versioned package, with an index; do not solve this with blanket --overwrite.

## 4. Roles and permitted actions

The planning model remains a planner. It writes this directory only, and does not implement the fixes or operate the GPU.

| Owner role | Task | Boundary |
|---|---|---|
| Existing execution/operator agent | Own N7 preflight, arming and runtime if its prior authorization is verified | No duplicate coordinator; no N6F rerun |
| Analysis implementation agent | Repair PF helpers and tests | Only agreed analysis/test files; coordinate with other editors |
| Evidence analyst | Regenerate complete PF outputs and interpret contrasts | New report directories; never modify raw runs |
| Manuscript agent | Create a new English edition after corrected evidence | Preserve old manuscripts; do not cite defective intervals |
| Planner | Accept scientific scope and decide whether anything follows N7 | No autonomous extra training |

Before edits, actual agent identities and owned paths must be recorded using the team's existing handoff convention. Do not create another competing state manager.

Prior authorization is not revoked. The runbook states that the user selected N7 Option A; the operator should verify the recorded scope rather than asking for the same approval again. This planning request itself does not constitute a new GPU launch.

## 5. Execution work packages

### T0 — Preserve and identify the completed state

**Owner:** analyst/operator, read-only first.

- Confirm N6F COMPLETE, two training terminals at 4000 updates, two 150-record PASS gates.
- Preserve N6D/N6F d24 models, N5 ACT d8/d24 anchors, saved processors, manifests, records and traces.
- Record that the old chain's “training nodes have no PASS gate” exit was an orchestration-reading defect, not a failed scientific run.
- Check whether a newer chain/N7 run has appeared since this plan's cutoff. Do not infer idleness from a missing lock alone.
- Do not delete older provisional PF files.

**Output:** FINAL_N6F_ACCEPTANCE.json and ASSET_INVENTORY.json in the new package.

### T1 — Repair statistical helpers and their independent tests

**Owner:** analysis implementation agent.

**Write scope:** scripts/pf_evidence.py, statistical/reporting sections of scripts/pf2_paired.py, tests/test_pf_evidence.py, plus a narrowly scoped new test file if needed.

Implement F1/F2, and remove false method names and unconditional detectability claims. Keep exact McNemar calculations, but validate counts and edge cases.

**Required tests:**
1. Reconstruct paired vectors with g entries +1, l entries -1 and remaining zeros; compare the mean and mean standard error against an independently calculated vector reference.
2. At fixed proportions, multiplying n, g and l by four should halve the plug-in standard error.
3. Swapping gain/loss negates the estimate and reverses interval endpoints.
4. Reject impossible counts, negative values and g+l>n.
5. Boundary cases (zero discordances, all gains, all losses) retain honest finite-sample uncertainty under the chosen publication interval.
6. For power, enumerate a small multinomial sample space independently, or omit power output. Never reuse the same invalid binomial-product model in the reference.
7. Check exact p values for (g,l)=(5,3) and (15,1).
8. A mutation restoring the omitted division must fail a reference-based test.

**Gate:** deterministic unit tests pass and method labels match the formulas. No GPU work is needed.

### T2 — Tighten provenance, pairing and audit semantics

**Owner:** analysis implementation agent.

**Write scope:** scripts/pf_evidence.py, pf1_ledger.py, pf2_paired.py, pf3_contract.py and relevant tests.

Implement F3–F5. Add regression cases for duplicated seeds, incomplete registered jobs despite a PASS label, mismatched conditions/validity, absent traces, failed initial-state comparisons, nested manifest schemas, completed N6F classification and missing code identities.

Use strict parsing and explicit failures in final mode; retain a separately labeled exploratory mode if needed.

Do not alter any experiment's success criterion or raw actions. Correct audit descriptions and validation logic rather than retroactively imposing a new physical task.

**Gate:** complete/partial/corrupt fixtures are distinguished; no false final acceptance. Changed reports identify prior defective methods.

### T3 — Regenerate the final N6F evidence package

**Owner:** evidence analyst.

Use a new directory, for example reports/post_n6f_final_v2_<timestamp>/, containing:
- pf1/: ledger, verification, label artifacts, retention inventory;
- pf2/: both 4201 and 4202 paired contrasts, validity audit, interpretation;
- pf3/: trace and later-path audit with explicit sampling coverage;
- INDEX.md: source/version hashes, links and superseded-output notice.

Do not pass --allow-partial. Do not overwrite the .runtime rehearsals or prior plans. If full verification cannot be achieved because assets were pruned, enumerate missing assets and limit the verdict.

The final interpretation must include both models. The seed-4201-only report is incomplete evidence, not a representative selection.

**Expected record-level facts:** 4/148→6/148 and 4/148→18/148; gain/loss counts 5/3 and 15/1. Unexpected differences from these numbers require investigation, not adjustment to the expected result.

**Gate:** all registered F cells included; corrected intervals and statistical assumptions disclosed; schedule change and development-window status retained.

### T4 — Complete N7 under its already selected bounded scope

**Owner:** existing execution/operator agent, not the planner.

Current prepared config: configs/n7_act_paired.json.  
Proposed output in the installed chain: runs/n7_act_paired.  
Scope: four existing N5 ACT d8/d24 checkpoints, A0 serial, home, resets 86000–86149, 150 each; 600 episodes; two-hour cumulative budget; no training.

Preflight must use the corrected installed chain and normal lock/process/identity controls. No change to scripts/run.ps1 merely to add a convenience branch if that would affect a live frozen run. Do not restart N6F.

Do not assume the chain was armed: no N7 run was present and the inspected receipt showed only the old false-failure exit. The operator must inspect current state and its recorded user authorization before taking the appropriate action.

Statistics repairs can proceed in parallel with authorized N7 execution only if their files are outside its frozen/runtime dependency scope and the team has agreed ownership. Do not delay or mutate scientific execution just to conceal a reporting bug.

**Gate:** four complete nodes, all planned reset IDs and valid exclusions checked, no skipped cells or injected outcomes. On budget/resource failure, preserve partial evidence and stop; no automatic expansion.

### T5 — Analyze N7 without inventing optimizer-seed matching

**Owner:** analyst, after T1–T4.

ACT uses optimizer seeds 3101/3102; Diffusion uses 4201/4202. Those IDs do not represent common initialization. Pair episodes by the observed home initial state, not by training-seed equality.

Before viewing N7 success counts, freeze a transparent contrast matrix:
- For each dose (8 and 24), compare each of two ACT checkpoints against each of two 1000-update Diffusion checkpoints: eight comparisons.
- For dose 24, compare each ACT checkpoint against each 4000-update Diffusion checkpoint: four additional comparisons, explicitly training-budget-mismatched.

Report all model-pair contrasts. The first family may use Holm across eight tests, the second across four; state that the analysis family was specified after earlier D/F results and before N7 outcome inspection, not externally preregistered. No selective pairing of the best ACT with the worst Diffusion is allowed.

For every comparison show planned/valid/matched counts, discordances, paired effect and chosen interval. These are dependent fixed-checkpoint comparisons, not twelve independent architecture replications. The same 86000 window is development data.

N6E's 87000-window counts remain separate. Use them as a sensitivity comparison, not as extra samples silently pooled into N7.

**Gate:** matched initial-state evidence supports pairing; all declared comparisons reported; architecture, normalization, observation-history, update-budget and evaluator-path differences are explicit.

### T6 — Deliver a bounded research closure

**Owner:** analyst + manuscript agent; planner reviews interpretation.

Deliver:
- Corrected final N6F report;
- N7 matched-reset report, or explicit incomplete status;
- A synthesis linking N1–N7 without pretending they were all one preregistered experiment;
- A new English manuscript edition and a short “what changed” table;
- A limitations/claim matrix distinguishing implemented, executed, verified and scientifically supported;
- A software-evidence update only if separately assigned to the copyright-material owner.

Default after T6: stop further training and prepare a phase-level empirical output. No automatic N8 or 8000/16000-update escalation.

## 6. Decision after the new evidence

| Result | Interpretation | Next action |
|---|---|---|
| F's second model improvement survives corrected audit, first remains small | Heterogeneous schedule/budget sensitivity | Keep both; no architecture-ceiling claim |
| N7 ACT remains stronger on the shared resets | Recipe/checkpoint-level difference under matched task instances | Report with training/observation/evaluator limitations |
| N7 narrows or reverses the earlier gap | Reset-window sampling materially affects the comparison | Revise narrative; do not discard the new window |
| Pairing/contract check finds a material defect | Some results may not support the intended comparison | Identify affected scope and propose minimal authorized repair |
| No clear population-level result despite completed runs | Limited training replication and confounds remain | Close as bounded empirical evidence, not a failed software project |

If more research is desired, select only one independently scoped question after this review. The earlier 18-model and 24-model designs remain optional proposals, not the default next action.

## 7. Output and ownership contract

Recommended final package:
- OWNER_HANDOFF.md
- FINAL_N6F_ACCEPTANCE.json
- ASSET_INVENTORY.json
- pf1/, pf2/, pf3/
- N7_MATCHED_COMPARISONS.csv
- N7_PAIRING_AUDIT.json
- FINAL_SYNTHESIS.md
- TEST_EVIDENCE.md
- CLAIMS_AND_LIMITATIONS.md
- INDEX.md

Record actual agent name, write paths, source hashes, runtime ownership, remaining budget and next owner. Preserve pre-existing work. Do not change doastra, lerobot, global dependencies or finished runs.

Commands in older runbooks are references, not fresh launch authorization. Prefer the execution team's verified entry points and do not create another orchestration layer.

## 8. Evidence boundary and checklist

This planner inspected:
- N6F final terminal, report and both gates;
- N6D/N6F episode records for both d24 seeds;
- PF helper, ledger, paired-analysis and trace-audit code;
- PF tests and rehearsal outputs;
- N7 config, chain registration and latest runbook;
- current directory/lock evidence.

The planner did not rehash all model binaries, replay simulation, execute PF scripts, run tests, arm N7 or edit implementation. Numerical calculations in this plan are independent sanity checks, not a substitute for the repaired formal report.

Before completion:
- [ ] N6F is classified COMPLETE dynamically.
- [ ] Both optimizer results are included.
- [ ] Standard errors scale correctly with n.
- [ ] Interval names and finite-sample behavior are honest.
- [ ] Invalid power/MDE claims are removed or replaced.
- [ ] Tests do not duplicate the production bug.
- [ ] Pairing rejects duplicate/missing/mismatched records.
- [ ] Frozen metadata are preferred to mutable configuration paths.
- [ ] Physical actions are not mislabeled normalized coordinates.
- [ ] RNG correspondence is investigated rather than asserted from keys.
- [ ] N7 launch status is verified, not assumed.
- [ ] The paper cites final packages rather than .runtime rehearsals.
- [ ] No unrequested new training starts.

Read [EXECUTOR_TASKS.md](EXECUTOR_TASKS.md) for the short work order and [REVIEW_EVIDENCE.json](REVIEW_EVIDENCE.json) for source hashes and numerical fixtures.

