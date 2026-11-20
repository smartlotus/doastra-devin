# Post-N6F Research Plan and Multi-Agent Execution Handoff

**Version:** 2026-09-19 / planning revision 1  
**Project root:** C:/Users/28389/Desktop/doastraforgpt  
**Planning snapshot:** approximately 18:28 China time, 2026-09-19; exact capture in EVIDENCE_SNAPSHOT.json.  
**Author's role:** scientific planner and evidence interpreter, not runtime operator or implementation owner.  
**Authority:** the user's current request authorizes investigation and planning documents. It does not authorize this planner to launch, pause, resume, modify, or terminate experiments.

This plan supersedes older suggestions to run N1–N5 again. It does not overwrite their protocols or the currently executing N6F configuration. PF labels below identify work packages, not implemented CLI commands.

## 1. Executive decision

The project has advanced substantially beyond the nine-student matrix. N1–N5 are complete within their actually executed scopes. N6 added coverage and same-data Diffusion studies; subsequent runs repaired execution limitations and enlarged the evaluation samples. N6F is now testing a 4000-update Diffusion recipe against the earlier 1000-update recipe.

The next priority is **close N6F, reconcile experimental identities and interpretation, then choose at most one additional scientific question**. Do not automatically launch the older 18-model or 24-model redesign.

Three interpretation corrections are essential:

1. A negative 4000-update outcome cannot rule out every form of undertraining or establish an architectural inability.
2. N6D and N6E use different reset windows and different evaluation implementations. They support clearly labeled, unpaired recipe-level observations; they are not a matched per-reset architecture comparison.
3. N6C's batching change and mid-run fixed-batch repair must remain visible. A PASS gate is not proof of numerical or distributional equivalence.

The most defensible current research theme is **the gap between fitting expert demonstrations and competent closed-loop control, with sensitivity to data selection, training schedule and execution protocol**. Spatial coverage remains relevant, but has not been isolated as the dominant cause.

## 2. Role and ownership agreement

The user has multiple agents working on the same project. Do not infer their names or assign work to an unverified agent identity. Before a mutation, the execution team must name the actual owner in its handoff record.

| Role | Responsibilities | Permitted write scope | Must not do |
|---|---|---|---|
| Planning agent (this conversation) | Interpret evidence, choose bounded questions, define outputs and decision rules | This dated plans directory and future explicitly requested planning artifacts | Own the GPU run, edit training code/configs, change gates or take over another agent's task |
| Existing N6F operator | Let the already authorized chain finish; use established recovery if needed | Its existing runtime ownership scope | Start a second coordinator or enlarge budgets without authorization |
| Analysis agent | Recompute committed records, reconcile denominators and identities, prepare scientific tables | A new dated reports directory | Rewrite raw runs, select favorable partial outcomes, use new GPU experiments implicitly |
| Implementation agent | Prepare a specifically selected follow-up and tests after resource/ownership clearance | Agreed new-version code and config scope | Hot-edit shared dependencies during N6F or treat a planning document as a launch token |
| Manuscript agent | Produce a new English edition from approved final evidence | New dated papers directory | Upgrade exploratory findings to causal claims or overwrite historical versions |
| Copyright-material agent | Maintain software feature/provenance materials | copyright_materials or a specifically assigned copyright directory | Equate low/high policy success with legal ownership or alter running research |
| User | Decide scientific scope, resource envelope and external release | Explicit authorization record | No routine operational micromanagement is required once a scope is authorized |

One agent may fill more than one role, but there must be **one active runtime owner**. Multiple readers are allowed; competing state writers are not.

This plan is a handoff artifact, not a broadcast or an assignment already delivered to named agents. Existing explicit authorizations remain valid within their original scope; do not repeatedly request the same approval.

### Current ownership evidence

- .runtime/campaign.lock points to runs/n6f_d4000_b10, coordinator PID 28596.
- state.json identifies child PID 32580 for eval_f_d24_4201_u4000 at the reviewed moment.
- The heartbeat advanced during this review and recorded 40/150 committed episodes at the saved cutoff.
- The chain receipt lists n6d → n6e → n6f, with D/E already accepted and F still pending.
- Process lookup found the lock PID, but CIM creation-time/command-line access was denied in this session. This planner has not independently certified PID creation-time identity. The operator must perform its normal identity checks before control actions.

Do not delete locks, clear STOP, re-arm the chain or open a new GPU worker as part of reading this plan.

## 3. What actually ran: stage crosswalk

Earlier proposals and actual executed stage definitions differ. Use the latter when writing results.

| Stage | Actual scope | Evidence/status | Interpretation limit |
|---|---|---|---|
| Original student matrix | 9 ACT students, 5000 updates, A0/A2, 23400 evaluations | Previously completed and verified | Three runs per allocation; shared candidate pool |
| N1 | Student learning/evaluation contract audit | reports/contract_audit_20260917/N1_CONTRACT_AUDIT.md | No defect found within that audit; not a proof that all physics, expert or later Diffusion/batching code is correct |
| N2 | Selected versus final checkpoint, 9 models × 2 × 5 conditions × 20 | COMPLETE; 18 eval gates; 1800 records, 1782 valid | Development diagnostic; not an untouched final test |
| N3 | Two home demonstrations, two ACT optimizer seeds, 1000 updates, initial/final home evaluation | COMPLETE; 9 nodes; 160 records, 156 valid | A sparse fitting probe, not the earlier proposed 40-demo/15000-update calibration |
| N4 | Three disjoint two-demo subsets from the same collection × two optimizer seeds | COMPLETE; 25 nodes; 480 records | Subset crossing, not independent demonstration collection cohorts |
| N5 | Nested home data sizes 2/4/8/24 × two ACT seeds, 1000 updates | COMPLETE; 33 nodes; 640 records, 592 valid | One nested prefix construction; count, composition and effective epochs are coupled |
| N6A | ACT tgt5s/tgt5f/cov13, two seeds, seven conditions, initial/final | 12 committed eval gates; 1008 records, 996 valid | Original parent run failed later in group B; completed A nodes remain usable |
| N6B | Serial Diffusion evaluation continuation | PAUSED, no complete nodes in reviewed snapshot | Reference/incomplete history, not a completed result |
| N6C first attempt | Batched Diffusion attempt | FAILED | Preserve failure; do not merge partial outcomes |
| N6C B10 | Four Diffusion checkpoints, initial/final, 20 home resets each | COMPLETE; 8 gates, 160 records, 3 successes | Data arms span a batching-code repair |
| N6D | Same four 1000-update Diffusion checkpoints, 150 home resets each | COMPLETE; 4 gates, 600 records, 592 valid | Batch 10, reset window 86000–86149 |
| N6E B10 attempt | ACT anchor through an incompatible batched route | FAILED | Exclude from authoritative ACT totals |
| N6E B11 | Four N5 ACT checkpoints, 150 home resets each | COMPLETE; 4 gates, 600 records, 596 valid | ACT A0 serial path, reset window 87000–87149 |
| N6F | Two d24 Diffusion students at 4000 updates, then 150 home resets each | RUNNING; first training complete, first evaluation partial | Same evaluation window as N6D; no final scientific conclusion yet |

Directories, rather than the reusable internal scope label, identify the experiment. N6E B11 reports scope=n6b_diffusion_eval but its config says policy=act and mode=act_a0. Do not relabel it as a Diffusion result.

### Source hierarchy

Frozen manifest/config and committed records → gate/terminal verification → generated report → runbook → memory notes.

Runbooks contain stale paragraphs such as “not launched,” conflicting episode counts, and corrected runtime estimates. Memory notes are retrieval aids, not statistical evidence.

## 4. Results that should guide planning

### 4.1 N1: useful audit, bounded conclusion

The N1 report found matching checkpoint/bundle normalization and checked action cadence, resets, dimensions, units and padding. This reduces concern about the specific reviewed mismatch hypotheses.

Its statement that all low performance is ruled out as a contract issue is too broad for later code: it did not test the entire expert collector or physics, and it predates the Diffusion learner and batched evaluator. Frame-key agreement alone is not proof of every semantic alignment property.

Do not repeat N1 wholesale. Audit only the later paths and unresolved contracts.

### 4.2 N2: final checkpoints do not uniformly win

Across nine models, final-minus-selected discordant totals favor final in six models and selected in three. Each has 99 common valid paired cases across five conditions.

A read-only recalculation over the 45 reported cell p-values gives minimum raw p=0.03125; all values become 1.0 under a 45-comparison Holm family. This is a retrospective family check, not evidence of equivalence or a retroactive preregistration.

The selector remains a contributor worth describing, but is not established as the single cause. Do not re-run the same N2 merely because its outcome is mixed.

### 4.3 N3/N4: fitting improved while closed-loop success remained low

N3 final normalized training probes are approximately 0.0796 and 0.0786; validation probes are 0.3594 and 0.3505; home outcomes are 5/39 and 3/39, against 0/39 initial controls.

N4 final home results:
- c0: 1/40, 2/40;
- c1: 2/40, 0/40;
- c2: 2/40, 0/40.

Four-time-point probes are not exhaustive trajectory fitting. Low normalized loss is not a guarantee of useful physical actions or robust closed-loop recovery. The three subsets come from one collection; no population variance attribution is warranted.

### 4.4 N5: the apparent preferred dose depends on the evaluation window

N5 final ACT results:

| Home demonstrations | Seed 3101 | Seed 3102 |
|---|---:|---:|
| 2 | 2/37 | 3/37 |
| 4 | 3/37 | 3/37 |
| 8 | 6/37 | 8/37 |
| 24 | 6/37 | 4/37 |

The planned denominator was 40, but three initially successful resets were excluded. Several downstream descriptions incorrectly render rates such as 6/37 as “6/40.” Use gate.valid and report both planned and valid counts.

Do not call eight demonstrations optimal or claim a monotonic dose-response. Under the larger new N6E window, the same 24-demo ACT checkpoints perform better than the eight-demo checkpoints. This changes the interpretation of the earlier apparent peak.

### 4.5 N6A: descriptive coverage contrast, not a clean causal isolation

Final ACT counts over the seven conditions:

| Arm | Training demos | Training support | Seed 4101 | Seed 4102 |
|---|---:|---|---:|---:|
| tgt5s | 20 | Five target/home cells, four per cell | 20/83 | 13/83 |
| tgt5f | 40 | Same five cells, denser home | 11/83 | 14/83 |
| cov13 | 52 | Adds object/joint cells | 18/83 | 20/83 |

Coverage, home density, demonstration count, trajectory content and effective exposure vary together. “Near-matched” 40 versus 52 is not identical budget, and tgt5s versus tgt5f changes the location mixture as well as count.

For cov13, evaluated object/joint ±20 locations are represented in its training support. Improvement there would support learned support expansion, not demonstrate generalization to entirely unseen positions.

Some documents say 37 total conditions; the listed construction is 36 offsets + home + historical anchor = 38. The execution manifest must settle the actual inventory.

The 243 accepted expert episodes include train, validation and test. The unused remainder is not automatically available training data.

### 4.6 N6D and N6E: stronger fixed-checkpoint estimates, not paired architecture evidence

| Policy recipe | Demos | First optimizer run | Second optimizer run | Evaluation path/window |
|---|---:|---:|---:|---|
| Diffusion, 1000 updates | 8 | 8/148 | 7/148 | B10; 86000–86149 |
| Diffusion, 1000 updates | 24 | 4/148 | 4/148 | B10; 86000–86149 |
| ACT, 1000 updates | 8 | 19/149 | 17/149 | A0 serial; 87000–87149 |
| ACT, 1000 updates | 24 | 37/149 | 38/149 | A0 serial; 87000–87149 |

These are clear recipe-level observations. Different windows do not prohibit an unpaired comparison, but they prohibit calling it a matched per-reset comparison.

Equal n=150 does not make checkpoints independently replicated 150 times. Each policy/dose has only two training runs. Different observation history, normalization type, optimizer settings and policy construction also remain.

Confidence-interval non-overlap is not a substitute for a valid contrast analysis or a prospective power calculation. The existing “highpower” folder name is not proof of adequate statistical power.

### 4.7 N6F: what is being tested

The first d24/4201 training terminal records 4000 updates and validation_l1≈0.17993. The first evaluation was 40/150 in the planning snapshot; the second training/evaluation pair was not complete. Do not extrapolate these partial outcomes.

The code computes the cosine fraction using (step−warmup)/(updates−warmup). Changing total updates from 1000 to 4000 therefore changes the learning-rate trajectory after warmup as well as training length.

N6F is a **budget-plus-schedule recipe intervention**, evaluated on a previously used N6D window. It is not a pure extra-update intervention on an otherwise identical training trajectory, nor untouched prospective confirmation of a hypothesis suggested by N6D.

Allowed conclusions after completion:
- Improvement: this longer scheduled recipe improves these checkpoints' home performance on the paired development cases.
- No clear improvement: this specific 4000-update intervention did not demonstrate a clear gain at the observed precision.
- Mixed optimizer outcomes: response is variable.

Forbidden conclusion: “No improvement rules out undertraining and proves the architecture cannot perform the task.”

## 5. Evaluation-version and reproducibility issues to reconcile

### 5.1 N6C is not bitwise equivalent to the serial evaluator

The preserved check compares three short episodes:
- Batch 1: maximum action discrepancy approximately 1.7e-4; no bitwise identity.
- Batch 3: differences appear as early as step 1; one success differs over the compared span.
- The reference could run to 1000 steps while the rehearsal was limited to 60, so its same_outcome field also reflects length differences.

These checks neither establish full-run statistical equivalence nor show that every batched result is invalid. Report exactly what was tested.

The B10 run has d8 nodes before the constant-batch repair and d24 nodes after it. N6D is the more useful later single-version source for those fixed checkpoints, provided the analysis agent verifies its frozen code and records.

### 5.2 Evidence repair must remain historical

N6 failed because a short-rehearsal runtime estimate led to inadequate formal per-node budgets. N6C encountered a shrinking-batch observation-queue error. N6E B10 failed before the serial ACT continuation. N6F initially marked a completed training node failed because a receipt key was misread; its operator corrected recovery and resumed.

Preserve these histories. Do not turn old FAILED terminals into COMPLETE to simplify a paper diagram. Map successor identities to the artifacts they legitimately reuse.

### 5.3 Retention and cleanup

Runbooks describe removal of intermediate checkpoints and rehearsal workspaces. Before planning any comparison, inventory what actually remains. Do not assume every historical checkpoint referenced by a plan is still loadable, or that Git contains model weights.

The next plan must preserve at least the N6D baselines, N6F final models, N5 ACT anchor models, their processors, training states where retained, manifests and raw evaluation records until the final review is accepted. This is a retention request to the owner, not permission for this planner to change files.

## 6. Work packages after N6F

### PF-0 — Let the existing owner close the active scope

**Owner:** existing N6F operator.  
**Dependencies:** none beyond the already authorized runtime.

- Continue only its existing four-node, eight-hour scope.
- Respect the current lock, STOP, resource guards and chain.
- On a pause/failure, preserve evidence and use the existing operator's recovery procedure; other agents must not independently restart it.
- On success, verify two 4000-update training terminals and two complete 150-episode evaluation gates.
- The chain ends at N6F. Do not append N7 automatically.

**Handoff output:** a new dated operator receipt listing run path, terminal, node counts, current checkpoint paths/hashes, any repairs and exact authorization scope.

**Acceptance:** full registered records or an honest explicit incomplete outcome. A planning threshold is not allowed to overwrite runtime verdicts.

### PF-1 — Produce one canonical evidence ledger

**Owner:** analysis agent; CPU-only, low-contention reads.  
**Dependencies:** completed stages can be reconciled now; F results enter only after PF-0.

For each node record:
- stage/run identity, policy, training checkpoint, update count and data IDs;
- train/validation/test roles and normalization source;
- optimizer, schedule, observation history, inference variant and evaluator version;
- condition, environment seed, inference RNG specification, batch/slot order;
- planned, committed, valid, excluded and successful counts;
- measured time with its timing boundary;
- receipt hashes, code-version scope, data-retention limitations.

Recompute gate totals from committed records and verify trace/checkpoint identities using the project's supported mechanism. Reconcile report rows against that ledger.

**Outputs:** reports/post_n6f_<date>/EVIDENCE_LEDGER.csv, PROTOCOL_DIFFERENCES.md, VERIFICATION.json, RETENTION_INVENTORY.json.

**Acceptance:** every number has a denominator and source. No mixture of failed attempts, development rehearsals and completed formal cells. Missing assets are listed, not recreated or silently substituted.

### PF-2 — Analyze the N6D–N6F paired development contrast

**Owner:** analysis agent.  
**Dependency:** both F model cells complete and usable baseline assets.

For each optimizer seed separately:
1. Match condition and environment seed; confirm recorded initial simulator states where available.
2. Check valid-reset masks.
3. Compare 1000-update and 4000-update outcomes using discordant counts.
4. Report paired success difference and an explicitly described interval.
5. If reporting exact McNemar tests, show both tests and a clearly labeled two-test multiplicity treatment. The family definition is an analysis clarification made during the study, not an external preregistration.
6. Preserve per-model outcomes. Do not pool the two models as 296 independent training replicates.
7. Report final distance, angular error, step count and physical action scale as secondary diagnostics.
8. Audit inference random-stream matching. Shared environment seeds alone do not imply shared diffusion noise realizations; any combined differences must be disclosed.

Also document the changed cosine schedule and the use of already-inspected development seeds.

**Outputs:** paired_budget_contrasts.csv, paired_validity_audit.json, N6F_INTERPRETATION.md.

**Acceptance:** no “architecture ceiling,” “undertraining ruled out,” or “high power proven” claim. If pairing is incomplete, fall back to an explicitly unpaired/mismatched-protocol account instead of forcing a paired test.

### PF-3 — Targeted audit of the later Diffusion and batching paths

**Owner:** implementation/audit agent, with an independent read-through if available; initially CPU-only.  
**Dependency:** coordinate file ownership with the operator; no hot edits.

Inspect only gaps not covered by N1:
- Two-observation training layout versus inference queue construction;
- action-chunk target alignment and executed action slice;
- normalization and inverse normalization from the actual Diffusion checkpoints;
- train/validation split integrity and exact IDs shared with N5;
- per-slot state, early termination, padding and dummy slots in B10;
- sampler randomness, global RNG use and batch-order dependence;
- correct identity of N6E as ACT despite its inherited scope label;
- whether normalized fitting probes are comparable across normalization schemes.

A code inspection cannot alone establish statistical distributional equivalence. If a concrete unresolved question needs execution, propose a separate bounded diagnostic; do not run it implicitly under this planning task.

**Output:** LATER_PATH_CONTRACT_AUDIT.md with findings labeled proven, supported by inspection, unresolved, or outside scope.

**Acceptance:** fix confirmed defects only under an authorized new version or owner-approved recovery. Do not manufacture a bug as an explanation for negative results.

### PF-4 — Choose a single outcome route

**Owner:** planner after PF-1–PF-3; user approves any new experimental scope.

| Outcome | Next route |
|---|---|
| F improves coherently and identity/contract checks pass | Report schedule/budget sensitivity; avoid architecture conclusions; consider one matched comparison only if publication needs it |
| F remains weak with no identified contract defect | Close with a bounded recipe-level negative finding; no endless 8000/16000/32000-step escalation |
| F varies by optimizer seed | Report heterogeneity; prioritize additional independent training/data evidence only under a new power/precision plan |
| Later-path audit finds a material defect | Preserve old results, quantify affected cells, and prepare a minimal corrected rerun; do not merge it silently |
| F cannot finish within its authorized limits | Close it as incomplete/blocked, preserve completed evidence, and report the exact missing scope |

Default route: **offline closure and manuscript synthesis**. No GPU expansion is the default.

### PF-5 — Optional minimal follow-up, at most one

Do not execute all options.

**Option A: matched-reset ACT anchor.**  
If a same-reset cross-policy table is important, evaluate the four existing N5 ACT d8/d24 checkpoints on N6D's 86000–86149 home window. Maximum 600 A0 episodes, no training; proposed total cap three hours after current throughput and storage preflight. Freeze an explicit intentional overlap/pairing declaration under a new run identity. This is a retrospective matched development comparison, not a new untouched confirmation study. It still compares different learned recipes and evaluation paths.

**Option B: teacher-replay versus student diagnostic.**  
If low Diffusion competence remains unexplained, define a fixed sample of six existing d24 training demonstrations, chosen by a frozen ID rule. Replay recorded expert actions and run the two completed F students from the same demonstration reset definitions: at most 6 + 2×6 = 18 episodes, proposed cap two hours. Verify reset reproducibility before execution. This diagnoses supported demonstration states and cannot serve as held-out generalization evidence. Preserve raw-unit action, position and angle traces. If exact resets cannot be reconstructed, stop rather than approximate them silently.

**Option C: no new experiment.**  
Write a completed development-study report with the acknowledged confounds and negative findings. This is a valid choice.

Each option requires a concrete implementation/readiness artifact, a frozen budget and authorization. Reuse existing verified interfaces where possible; no new generic framework or unrelated refactor is requested.

## 7. Publication and project closure

The September 17 manuscript describes the original completed matrix, not all later diagnostics. Preserve it as a historical version.

After PF-1–PF-3, a manuscript agent should create a new English edition with:
- A stage diagram distinguishing scientific interventions from engineering retries;
- Per-run counts and correct valid denominators;
- N2's mixed checkpoint-selection result;
- N3/N4's sparse-fit versus rollout gap;
- N5 and N6E's differing dose observations, without declaring an optimal demonstration count;
- N6A's bundled coverage/count/density intervention;
- N6D/E's recipe-level, unpaired contrast;
- N6F's budget-plus-schedule result and post-development status;
- Explicit evaluator-version, RNG and failure-history limitations.

Do not claim the original historical Diffusion advantage and the new weak Diffusion students contradict each other directly. They concern different trained policies and data/recipes.

This accumulated project can support a bounded empirical study, but additional episode counts do not automatically establish novelty, model-family causality or publication acceptance. If explanation remains limited, narrow the contribution rather than inventing a mechanism.

Copyright-material work can proceed independently on implemented software features, but revised batching/continuation functions must be documented as software capabilities, not “proven optimal policy selection.”

## 8. Minimal coordination protocol

Use the execution team's existing claim mechanism if one is already authoritative. Otherwise place a lightweight handoff file in the new reports package; do not create a competing global lock manager.

The handoff must contain:
- actual agent/operator identity and role;
- current task and allowed write paths;
- source run identities and code/config hashes;
- GPU ownership and expected release condition;
- blockers and remaining authorized budget;
- completed outputs and verification evidence;
- next owner and whether a new launch is authorized.

Before mutation, check this handoff and actual process/lock identity. A stale memory note or a plan's proposed filename is not ownership.

Parallel-safe work now: literature review, drafting, inventory and low-load CPU analysis with separate output paths. Unsafe without owner coordination: source/config changes, simulation, training, GPU benchmarks, global dependency changes, data cleanup, control actions.

The scientific planner does not assume an unclaimed GPU is free; the operator verifies it after the current chain releases resources.

## 9. Acceptance checklist for the execution team

- [ ] N6F terminal and all required gates are verified, or its incomplete state is explicit.
- [ ] The current process owner and child identity are known before any control action.
- [ ] Canonical ledger separates N6A, failed B/C attempts, corrected C, D, E and F.
- [ ] N5 counts use 37 valid cases, N6D uses 148, N6E uses 149.
- [ ] ACT–Diffusion differences are not mislabeled as paired when seed windows differ.
- [ ] N6F's schedule change and already-used evaluation seeds are disclosed.
- [ ] Batch-version and random-stream limitations are recorded.
- [ ] Pointwise reliability intervals are not described as simultaneous workspace guarantees.
- [ ] Two optimizer seeds and one expert collection are not called broad independent replication.
- [ ] Missing pruned assets are listed rather than silently recreated.
- [ ] New paper and analysis versions preserve old evidence.
- [ ] No new experimental scope starts solely because this plan exists.

## 10. Local evidence and navigation

- [Planning snapshot](EVIDENCE_SNAPSHOT.json)
- [Source hashes](INPUT_SHA256.json)
- [Execution brief](EXECUTOR_BRIEF.md)
- [N6 operations and repair history](../../docs/N6_RUNBOOK.md)
- [N6 original scientific plan](../../docs/N6_PLAN.md)
- [N1 audit](../../reports/contract_audit_20260917/N1_CONTRACT_AUDIT.md)
- [N6 consolidated report, subject to corrections above](../../reports/n6_consolidated_20260918/report.md)
- [N6 batching checks](../../reports/n6c_equivalence_20260918/README.md)
- [N6 batch repair history](../../reports/n6c_fix_20260918/README.md)
- [Earlier final-matrix report](../../reports/final_review_20260917/FINAL_REVIEW_AND_NEXT_PLAN.md)

Review scope: targeted manifests, terminals, heartbeats, committed node gates, numerical reports, the N2 contrast table, and relevant code. This planning review is not a full replay, checkpoint-binary rehash, or independent reproduction of every new run.

**Required next action:** the existing operator finishes the already authorized N6F scope; analysis agents reconcile completed evidence in separate output directories; the planner then selects closure or one bounded follow-up. No other agent should start a competing campaign based on this document.

