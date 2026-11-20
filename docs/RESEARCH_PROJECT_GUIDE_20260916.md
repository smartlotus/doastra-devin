# Research Project Guide: Questions, Evidence, and the Road Ahead

**Date:** 2026-09-16  
**Audience:** A beginning researcher and AI assistants supporting this project.  
**Project:** C:/Users/28389/Desktop/doastraforgpt  
**Status:** Explanatory guide and research roadmap; no experiment is launched or resumed by this document.

## How to read this guide

Read Sections 1–4 to understand the project, Sections 5–8 to choose the next scientific question, and Sections 9–12 to coordinate AI work and prepare a paper.

The evidence cutoff is the previously saved snapshot at **2026-09-15 23:09:07 China time**. The user states that progress is paused at that point. The stored heartbeat says RUNNING because it was captured before that pause; this document does not independently verify the current process state.

Use [the frozen snapshot](../plans/20260915_next_stage/evidence_snapshot.json) for current evidence and [the detailed next-stage plan](../plans/20260915_next_stage/NEXT_STAGE_RESEARCH_PLAN.md) for implementation requirements. Earlier documents retain obsolete statements such as “the matrix has not started.” Also distinguish the **three conditions** in local confirmation from the **13 conditions** in student evaluation.

## 1. What is this project studying?

### The central question

**When a visuomotor imitation policy works at one position, where else does it work, and how does a limited demonstration set's spatial coverage affect its performance?**

In plain language: a simulated robot arm learns to push a T-shaped object into a target. We move the object, the target, or both, then measure where the learned behavior succeeds and fails. We compare existing policies and investigate whether changing the training examples' locations helps new students.

| Research layer | Question | Evidence needed |
|---|---|---|
| Evaluation | Does performance depend on spatial configuration? | Success counts at specified positions and paired policy comparisons |
| Explanation | What contributes to observed differences? | Controlled checks of execution, data, training randomness, and model selection |
| Intervention | Can a deliberate change improve performance? | Matched experiments on fresh data with training replication |

Evaluation is already substantially complete. Explanation is partly investigated. Intervention currently consists of an unfinished initial coverage study and a proposed stronger protocol.

### What the project is not claiming

It is not a proof that ACT is universally better than Diffusion; a new VLA architecture; a completed routing or distillation method; a solved sim-to-real problem; or a certified continuous workspace boundary.

The **new demonstrations** are generated without teleoperation. Historical checkpoints retain their historical training sources; the entire project cannot be described as never having used human-origin training data.

### The long-term objective

Measure where policies work, diagnose why their performance changes, test whether a fixed data budget expands useful spatial coverage, and eventually check whether the result extends to another model or simulated task. These are successive evidence levels, not conclusions to assume in advance.

## 2. Understanding the system

### 2.1 The task

This is a **MuJoCo robotic-arm PushT environment**, not an interchangeable copy of every benchmark called PushT. The arm, cameras, dynamics, action space, and success rule matter.

The policy receives two RGB images and a five-dimensional joint state. It issues a two-dimensional absolute planar control target every 0.1 seconds. A neural-policy episode ends when position error is at most 15 mm and orientation error at most 5 degrees, or when termination occurs. The maximum is 1000 control steps.

Initially successful resets remain in the raw records but are excluded from the valid success denominator. The simulation expert has an additional ten-step stable-hold requirement. Expert acceptance and neural-policy success therefore use different criteria.

### 2.2 The components

| Component | Role | Important distinction |
|---|---|---|
| Historical ACT checkpoint | Existing policy evaluated under perturbations | Not trained by the new student experiment |
| Historical Diffusion checkpoint | Existing comparison policy | Historical training was not harmonized with ACT |
| ACT A0 | Six-step execution without temporal ensembling | An execution mode, not a new architecture |
| ACT Step1 | One-step execution without temporal ensembling | Used in the execution-mechanism comparison |
| ACT A2 | Replanning every step with temporal ensembling | Shares ACT weights with the other modes when comparing historical policies |
| Simulation expert | Produces actions using simulator truth and candidate lookahead | Has privileged information unavailable to students |
| New ACT students | Learn selected expert trajectories | Fresh policy training with common ImageNet visual initialization |

A new student performing worse than an old checkpoint does not by itself show that expert data is defective. Data quantity, distribution, training, and checkpoint selection differ.

### 2.3 Three kinds of spatial change

- **Object translation:** move the object's starting position, retain the goal.
- **Goal translation:** move the goal, retain the object reset.
- **Joint translation:** move both by the same vector.

Joint translation retains object-to-goal relative translation but leaves the robot and cameras fixed. It is not a symmetry transformation of the complete system. Appearance, reachability, and contact paths may still change.

This distinction is central: a policy may tolerate a different object start yet fail when the goal itself moves.

## 3. From the beginning: what each step did

This is a scientific history, not a claim that every engineering task occurred sequentially.

| Step | Work performed | Why it was needed | What it established |
|---|---|---|---|
| H0: Initial motivation | Considered ACT/Diffusion accuracy and execution cost, with routing or distillation as possible directions | Find an actionable research problem | Motivation, not proof that either method was necessary or unnecessary |
| H1: Reframing | Identified concern about behavior tied to fixed positions | Ask a broader question than model ranking | A testable spatial-generalization problem |
| H2: Project isolation | Built in doastraforgpt, retaining lerobot resources read-only and leaving doastra untouched | Protect parallel work and provenance | An engineering boundary |
| H3: Reliable workflow | Added frozen jobs, hashes, gates, checkpoints, pause/resume and TUI | Make long runs recoverable and inspectable | Execution integrity, not scientific success |
| H4: Short rehearsals | Exercised policy and expert interfaces before long runs | Detect configuration and control problems cheaply | Selected code paths execute |
| H5: Reference baseline | Collected 240 records across execution configurations and repeated inference | Establish reference behavior | Baseline evidence; repeated inference is not repeated training |
| H6: Spatial exploration | Collected 1520 records across 38 conditions for A2 and Diffusion | Find spatial failures and disagreement | Exploratory response patterns |
| H7: Execution mechanism | Collected 520 additional records | Investigate action cadence and temporal ensembling | Execution settings matter; no universal A2 advantage established |
| H8: First confirmation | Seven conditions, two policies, 100 paired states each: 1400 records | Check selected findings on new initial states | No detected difference in this seven-condition family; not equivalence |
| H9: Expert data | Attempted 248 demonstrations and accepted 243 | Remove the need for new human teleoperation | A quality-controlled simulated dataset |
| H10: Training rehearsal | Completed 150 real optimizer updates and a recovery equivalence check | Verify training and checkpoint restoration | Actual parameter changes and reproducible next-update restoration |
| H11: Learning pilot | Trained 1000 updates on 16 home demonstrations | Test whether the data produces any task-learning signal | Initial 0/20 versus trained 4/20; an engineering gate, not high competence |
| H12: Local confirmation | A0/A2/Diffusion at home and two +20 mm conditions: 900 records | Confirm a scan finding missed by the first selection | Strong local differences between tested checkpoints |
| H13: Paired expert diagnosis | 60 attempts at local-confirmation states, 57 accepted | Investigate feasibility with a privileged expert | Aggregate acceptance, not proof every policy failure is solvable |
| H14: Student coverage matrix | Three selection rules × three training seeds | Test coverage under equal demonstration count | Partially complete at the cutoff |
| H15: Manuscript snapshots | Wrote an evidence-limited paper with actual figures and source hashes | Organize findings and expose missing evidence | A draft, not an accepted paper or a completed study |

### 3.1 Why the scan has 38 conditions

Three perturbation types × two axes × six offsets (−40, −20, −10, +10, +20, +40 mm) give 36 conditions. Home and a historical goal anchor give 38.

Two policies × 38 conditions × 20 initial states give 1520 planned evaluations. These are discrete measurements. Connecting points does not certify performance between them.

### 3.2 Why there are nine students

The original candidate pool has 40 accepted train demonstrations: home has 24; goal x/y ±20 mm each has four.

Every student receives 20 trajectories:

- Home-only: 20 home trajectories.
- Random: 20 from the full 40-trajectory pool.
- Balanced: four from each of the five positions.

Three optimizer seeds, paired with three selection seeds, give nine students. Each student has A0 and A2 evaluated at 13 goal conditions with 100 initial states: 2 × 13 × 100 = 2600 planned rollouts.

The complete matrix is 23400 planned evaluations, but only **three trained models per data rule**. Thousands of episodes cannot replace independent training repetitions.

### 3.3 Why the current pipeline has 24 nodes

Its first six nodes are data preparation, pilot training, initial-pilot evaluation, trained-pilot evaluation, local historical-policy confirmation, and paired expert diagnosis. Nine train/evaluate pairs contribute another 18 nodes. Reporting follows.

The 24 engineering nodes, the H0–H15 history above, and proposed P0–P5 below are different organizational levels. They should not be added together as one experiment count.

## 4. Where the project is paused and what we know

At the frozen cutoff:

- Eight matrix students completed 5000 updates.
- Seven completed all 2600 planned evaluations.
- Random/303 was partly evaluated; the captured counter is 795/2600.
- Balanced/303 had not completed training.
- No final campaign terminal exists.
- Only seeds 101 and 202 form complete three-group comparison blocks.

### 4.1 Completed local-policy results

| Condition | ACT A0 | ACT A2 | Diffusion |
|---|---:|---:|---:|
| Home | 79/100 | 74/100 | 83/100 |
| Goal x +20 mm | 22/100 | 29/100 | 70/100 |
| Joint x +20 mm | 13/100 | 35/100 | 63/100 |

Three locally planned comparisons survived Holm correction: A0–Diffusion and A2–Diffusion at goal x +20 mm, and A2–Diffusion at joint x +20 mm. Home was not one of those three primary comparisons.

The evidence concerns these policy instances, reset conditions and execution configurations. It is not an architecture-wide causal result.

### 4.2 Completed student blocks show why repetition matters

This compact table uses A0. The companion September 15 numerical snapshot preserves both inference modes.

| Seed | Data rule | Home | ±30 mm goal offsets |
|---|---|---:|---:|
| 101 | Home-only | 33/98 | 33/398 |
| 101 | Random | 22/98 | 36/398 |
| 101 | Balanced | 40/98 | 63/398 |
| 202 | Home-only | 31/98 | 22/398 |
| 202 | Random | 36/98 | 69/398 |
| 202 | Balanced | 18/98 | 33/398 |

Balanced coverage looks promising in seed 101. In seed 202, random performs better, and balanced home performance is lower. The right question is now: **when is the coverage effect stable, and what other factors contribute to the variation?**

This is not a failed research project. It is evidence against an overly simple interpretation.

### 4.3 The evaluated checkpoint is not always the final checkpoint

All six models in the two complete blocks trained for 5000 updates. Five were evaluated using a validation-selected step-3000 checkpoint; balanced/202 used step 2000.

Validation selection is legitimate, and an earlier checkpoint is not automatically a bug. Sparse offline action error may nevertheless rank checkpoints differently from closed-loop success. This needs a controlled diagnostic.

### 4.4 Claim boundaries

| Claim | Evidence status |
|---|---|
| Measured performance depends on spatial conditions | Supported |
| Local differences exist between the tested ACT and Diffusion checkpoints | Supported for the specified comparison family |
| New demonstrations can be generated without teleoperation | Demonstrated in this simulation workflow |
| Expert data produces some student task-learning signal | Supported by the pilot |
| Balanced coverage reliably improves performance across training seeds | Not established |
| Checkpoint selection caused the poor results | A hypothesis, not demonstrated |
| ACT is universally faster and more accurate | Not supported |
| A continuous reliable workspace has been identified | Not established |
| Findings transfer to real robots or VLA models | Not tested |

## 5. What makes this research rather than just running code?

An experiment connects a question, a controlled comparison, a measurement, and an interpretation.

For the coverage study:

- **Question:** Does coverage improve generalization with 20 demonstrations?
- **Intervention:** Change which trajectories are selected.
- **Controls:** Match the policy family and registered training recipe.
- **Measurement:** Success on explicitly defined spatial tests.
- **Replication:** Repeat training.
- **Interpretation:** Report effects and variability without turning rollouts into independent models.

There are important limits. Shared normalization uses all 40 candidate train trajectories, and selection seed and optimizer seed change together in the original matrix. This does not make the experiment worthless, but it limits attribution.

A software test answers whether computation behaves as specified. An experiment produces evidence about a question. A publishable contribution must also explain what the evidence teaches beyond prior knowledge.

A negative or inconsistent result can be useful when the question and controls are informative. It does not become publishable merely because it is negative.

## 6. The recommended next scientific workflow

**Preserve the pause → authorized completion of the current matrix → audit → diagnose → calibrate → controlled replication → independent confirmation → choose the next question.**

The detailed protocol is already in the September 15 plan. Below is its beginner-oriented explanation.

### P0 — Close the current experiment

Finish the remaining work only after an authorized resume, then verify all planned records. Report every data group, training seed, mode, and position. Preserve failures and initial-success exclusions.

**Purpose:** Read the full experiment before designing conclusions around part of it.  
**Output:** Complete matrix, verification record and claim-by-claim update.

### P1 — Audit the data-to-action chain

Inspect image/state synchronization, action units and coordinates, temporal alignment, padding, normalization, policy resets and checkpoint identity. Replay only bounded examples when required.

**Purpose:** Ensure the student learned the action associated with the correct observation.  
**Decision:** A proven defect requires a versioned repair and an assessment of affected evidence. No demonstrated defect means proceed without inventing a repair.

### P2 — Compare selected and final checkpoints

Use the six complete students from seeds 101/202. Compare selected and step-5000 checkpoints on fresh development resets, under A0 at five supported locations: at most 1200 episodes.

**Purpose:** Determine whether model selection contributes to measured outcomes.  
**Decision:** Report each model's difference. Do not replace historical results or choose a winner separately at each final-test location.

### P3 — Check basic learning before interpreting generalization

If necessary, run a bounded fixed-data calibration with two optimizer seeds and a 15000-update schedule. Use the detailed plan's deterministic development rule to select one common training horizon.

The 60% home success requirement is an engineering prerequisite, not a statistical reliability certificate.

**Purpose:** Distinguish a model that has barely learned the task from one that learns home but fails away from it.  
**Decision:** If bounded calibration fails, report a learning bottleneck and stop expansion.

### P4 — Separate data realization from optimizer randomness

Generate two independent expert cohorts, preserving the original home-heavy pool composition. Freeze three data-rule subsets within each cohort and train each with three optimizer seeds: 18 students.

**Purpose:** Separate changes in demonstrations from changes in initialization and optimization.  
**Status:** Proposed, not implemented by this guide. It should run only after earlier gates justify the cost.

### P5 — Confirm on untouched test data

Freeze the recipe, selection rule, 13 goal conditions and A0 mode before viewing new confirmation results. Use a new collision-checked seed namespace. The primary contrast is balanced minus random at ±30 mm.

**Purpose:** Test a decision without using the answer to redesign that decision.  
**Output:** Per-model and per-cohort effects, including positive, null, mixed, or trade-off outcomes.

Once a test set guides development, it is no longer untouched confirmation data for a new intervention.

### Recommended next authorization scope

The first recommended scope is **current-run closure and P0–P3**, not automatic launch of the 18-model study. Preparing later code is separate from authorizing later computation.

The next-stage document includes proposed command names. They must be implemented and verified before an execution AI presents them as runnable.

## 7. Future research directions

These are conditional alternatives and extensions, not commitments to run everything.

| Direction | Scientific question | Entry condition | Required evidence |
|---|---|---|---|
| A. Spatial characterization | Where do policy rankings or failures change? | Available now | Clearly defined positions, paired states, uncertainty and negative results |
| B. Checkpoint diagnostics | Does offline selection track closed-loop competence? | Immediate diagnostic priority | Fixed checkpoints, fresh development resets, independent confirmation of any revised selector |
| C. Controlled coverage | Does positional coverage help beyond randomness? | Adequate basic learning | Crossed data cohorts and optimizer seeds |
| D. Automated acquisition | Can the expert allocate a fixed budget better? | Stable learners and reliable baselines | Separate acquisition/development/final sets and full collection costs |
| E. Geometry-aware representation | Would relational coordinates reduce sensitivity to absolute position? | Persistent spatial failures after adequate learning | Matched representation intervention and consistent observation/action transformations |
| F. Same-data ACT–Diffusion | Do differences persist with comparable expert training data? | Stable data/training protocol | Both learners on identical splits with transparent tuning and compute |
| G. Boundary estimation | Can useful operating regions be estimated with uncertainty? | Enough spatial evidence and usable competence | Declared reliability threshold and explicit sampling/model assumptions |
| H. Cross-task evaluation | Does the result extend beyond this task? | A meaningful within-task finding | A second fully simulated task and new held-out tests |
| I. Routing/distillation | Can a real success–cost trade-off be improved? | Demonstrated complementarity or justified compression need | End-to-end baseline comparisons including overhead |

### Why acquisition is not the immediate next experiment

An unstable student or unreliable selector can make acquisition appear beneficial for reasons unrelated to selecting informative data. Establish a trustworthy baseline first.

Equal accepted demonstrations and equal collection cost are different budgets. A future acquisition study must count failed expert attempts, lookahead computation and learner diagnostic rollouts, not only accepted trajectories.

### Why representation is a separate intervention

Changing absolute actions to relative coordinates may require consistent changes to image processing and control semantics. Translating images without transforming labels can corrupt demonstrations. Do not silently introduce such a change into an existing experiment.

If training support expands beyond ±20 mm, a former ±30 mm extrapolation test may become interpolation. Update the scientific interpretation rather than retaining the more impressive label.

### Why cross-model and cross-task studies come later

The existing fixed-checkpoint comparison already answers a useful instance-level question. Same-data retraining would answer a stronger but different question. Add it after stabilizing the training protocol, not merely to increase the number of models in a paper.

A second simulated task can test broader applicability without human teleoperation. It still requires its own data, success definition, controls and evaluation protocol.

## 8. Overall roadmap and stopping rules

| Horizon | Intended achievement | What remains postponed |
|---|---|---|
| Current closure | Complete and audit the nine-model matrix | Claims based on unfinished cells |
| Bounded diagnosis | Identify the immediate measurement or learning bottleneck | Unconditional large-scale acquisition |
| Controlled replication | Estimate coverage effects across data and optimizer variation | Claims about all imitation models |
| One targeted intervention | Improve a diagnosed limitation | Several simultaneous changes that obscure cause |
| External validation | Test another model or simulated task | Real-world transfer claims without evidence |
| Publication | Present a precise contribution with reproducible evidence | Guaranteed positive results or acceptance |

Budget evaluation and storage, not just training. Calendar deadlines are not scientific acceptance gates.

Stop expansion when evidence integrity is unresolved, a bounded learning diagnostic fails, required data quotas cannot be met, a resource budget is exhausted, or the user pauses. Preserve the evidence. A stopped or skipped branch is not a scientific success, but it can be a correct workflow outcome.

## 9. What could become a paper?

### Route 1: Empirical characterization

Focus on spatially conditional behavior, paired confirmation, and the limits of reference-position rankings. The student comparison can remain exploratory or supplementary.

The contribution must be more informative than simply stating that generalization is difficult.

### Route 2: Controlled data study

Focus on whether fixed-budget coverage changes performance and how effects vary across data cohorts and training seeds.

The challenge is separating data effects from other factors and reporting a small, inconsistent, or reference-performance trade-off honestly.

### Route 3: Method paper

A method paper needs an implemented intervention and credible comparisons. Adaptive acquisition or a geometry-aware representation could be candidates, but their effectiveness has not been established here.

### Readiness questions

- Can the main question be stated in one sentence?
- Is the comparison or intervention clear?
- Is every result traceable to a completed run and denominator?
- Are training repetitions distinguished from episode repetitions?
- Do claims stay within the evidence?
- Is prior work acknowledged?
- Are negative outcomes, selection rules and failures retained?
- Was the final test untouched by the decisions it evaluates?
- Are provenance, versions, author declarations and release permissions documented?

The existing [English manuscript](../papers/20260913_completed_evidence/manuscript_en.md) uses an older snapshot and the completed seed-101 student block. It is not an analysis of the eventual nine-model matrix. Create a new dated paper version when the evidence changes.

## 10. Working with AI as a beginning researcher

### Assign responsibilities explicitly

| Role | Responsibility |
|---|---|
| Human researcher | Own the goal, budget and final scientific claims |
| Planning AI | Formulate questions, controls, metrics, budgets and decision rules |
| Execution AI | Implement the protocol, preserve state, verify behavior and report failures |
| Analysis AI | Recompute results, inspect denominators and separate evidence from explanation |
| Literature AI | Verify primary sources and constrain novelty claims |
| Writing AI | Produce professional English consistent with completed evidence |

One AI may fill several roles. Agreement between AIs is not independent experimental replication. An AI review marked PASS does not authorize new computation.

### Ask five questions before accepting an experiment

1. What uncertainty will it resolve?
2. What changes and what is controlled?
3. Which outcome would contradict the hypothesis?
4. What is the resource limit?
5. What decision follows each outcome?

If these cannot be answered, the proposal may be activity rather than a well-specified experiment.

### Prompt for an analysis AI

> Read C:/Users/28389/Desktop/doastraforgpt/docs/RESEARCH_PROJECT_GUIDE_20260916.md and the referenced frozen evidence. Work only in doastraforgpt; do not access doastra or modify lerobot. Identify complete and incomplete comparison blocks. Recompute counts and effects from the named records, retain model-level replication, and distinguish observation from explanation. Write an English report with evidence paths and limitations. Do not launch training, resume a pipeline, tune models or overwrite historical results.

### Prompt for an execution AI

> Read AGENTS.md and plans/20260915_next_stage/NEXT_STAGE_RESEARCH_PLAN.md inside C:/Users/28389/Desktop/doastraforgpt. Implement only the requested P0–P3 scope after confirming affected source dependencies are not in use. Reuse existing explicit-checkpoint handling, resource checks, locks, STOP and TUI. Verify with proportionate tests and an explicitly labeled bounded rehearsal when needed. Produce an English readiness report with implemented commands. Do not launch the new formal protocol without explicit user authorization.

### Prompt for a writing AI

> Update the English manuscript from the newly frozen evidence package I identify. Create a new dated copy. Preserve all planned training repetitions and favorable and unfavorable outcomes. Do not invent experiments, references, images or author statements. Distinguish policy-instance differences, data effects and untested mechanisms. Verify primary sources for new literature claims. State the evidence cutoff and audit scope.

## 11. Beginner's glossary

| Term | Meaning here |
|---|---|
| Demonstration | A trajectory of observations and expert actions |
| Student | A learned ACT policy imitating selected demonstrations |
| Expert | A simulator-based planner with information unavailable to the visual learner |
| Checkpoint | Saved model parameters and, for recovery, optimizer and random state |
| Optimizer update | One parameter update, not one task episode |
| Rollout / episode | One task attempt from a reset |
| Training seed | Random settings for initialization and training |
| Reset seed | Settings generating an evaluation initial state |
| Validation set | Data used under a stated development or selection rule |
| Test set | Data reserved to evaluate the frozen decision |
| Generalization | Performance beyond the configurations represented during learning |
| Interpolation / extrapolation | A geometric relation to training-position support, not an image-distribution guarantee |
| Baseline | A comparison condition for interpreting a change |
| Ablation | A controlled change or removal of a component |
| Confound | Another changed factor that could explain an apparent effect |
| Paired comparison | Comparing policies on the same initial states |
| Confidence interval | Uncertainty under a stated sampling model |
| Multiplicity correction | Accounting for several tests within a defined family |
| Pseudo-replication | Treating dependent repetitions as independent models |
| Engineering gate | A practical next-step rule, not necessarily a significance test |
| Negative result | Evidence that does not support the proposed effect under tested conditions |
| Provenance | Records identifying the data, code, model and configuration behind a result |

## 12. File map and immediate next decision

| Location | Purpose |
|---|---|
| runs/campaign_20260906_133552_3b44e6f2 | Completed first-round evaluation and expert collection |
| runs/student_campaign_20260910_095428_89133ce2 | Current matrix, incomplete at the cutoff |
| plans/20260915_next_stage/evidence_snapshot.json | Frozen progress and evidence scope |
| plans/20260915_next_stage/region_counts.csv | Completed seed-101/202 regional counts |
| plans/20260915_next_stage/NEXT_STAGE_RESEARCH_PLAN.md | Detailed proposed protocol, gates and budgets |
| docs/STUDENT_RUNBOOK.md | Existing operation and recovery instructions |
| papers/20260913_completed_evidence | Historical paper, figures, tables and audit scripts |
| AGENTS.md | Project boundaries and publication-language preferences |

The immediate decision is whether to authorize completion of the remaining current matrix. That is separate from authorizing new checkpoint diagnostics or the 18-model study.

After closure, read the complete evidence first. If the group ordering stabilizes, quantify it. If it remains mixed, examine the specified alternatives. Neither outcome requires forcing the project back to the original routing idea.

The research path is a sequence of questions answered with controlled evidence. A useful output can be a measured difference, a diagnosed limitation, a failed hypothesis or a validated improvement. Every next experiment should have a reason and an interpretable outcome.

