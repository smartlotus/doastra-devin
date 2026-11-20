# Comprehensive Long-term Research Plan (L1): Spatial Generalization in Robotic Manipulation

**Document Version:** 1.0  
**Date:** 2026-09-25  
**Track:** L1 Long-term Research (Research and Development)  
**Status:** Planning Document - Not an Authorization for Execution

---

## Executive Summary

This document provides a comprehensive research plan to achieve the L1 long-term objective: **developing and independently validating an effective, novel, and reproducible spatial generalization method for robotic manipulation tasks**. The plan integrates two parallel first-class tasks (PushT and CubePlace), building upon completed S1 short-term empirical findings while maintaining strict separation between completed and ongoing work.

### Current State
- **S1 Track (Short-term):** COMPLETE - Nature-structured English empirical manuscript delivered
- **L1 Track (Long-term):** RESEARCH AND DEVELOPMENT - Method effectiveness and novelty not yet established
- **PushT Status:** N9 formal spatial response matrix interrupted but resumable; method development tools ready
- **CubePlace Status:** C3 home pilot complete (0/4 success, H1/H2/H3 hypotheses rejected); R3 or C4 paths available

### Research Objective
Develop a **validated spatial generalization method** that demonstrates:
1. **Effectiveness:** Reproducible performance improvements in held-out spatial conditions
2. **Novelty:** Clear differentiation from existing approaches (DataMIL, RECALL, MimicGen, active imitation)
3. **Mechanism:** Interpretable evidence of how and why the method works
4. **Generality:** Demonstration across multiple tasks with understood failure boundaries
5. **Efficiency:** Documented computational and data costs

---

## 1. Project Architecture and Context

### 1.1 Research Track Separation

| Track | Status | Scope | Not Included |
|-------|--------|-------|--------------|
| **S1 Short-term** | COMPLETE | Empirical manuscript documenting spatial sensitivity, execution modes, recipe effects | Author metadata, submission, N9 formal results, new method validation |
| **L1 Long-term** | IN PROGRESS | Novel generalization method with independent validation | S1 manuscript revision, already-completed experiments |

**Critical Principle:** L1 experiments do not reopen S1. S1 completion does not wait for L1 results.

### 1.2 Dual First-Class Task Structure

```
L1 Long-term Research
├── PushT (2D pushing task)
│   ├── N9: Spatial baseline (interrupted, resumable)
│   ├── N10: Independent cohort design (tools ready)
│   └── M1: Paired-failure acquisition method (prototype implemented)
│
└── CubePlace (3D pick-and-place task)
    ├── C3: Home capability establishment (0/4, hypotheses H1/H2/H3 rejected)
    ├── C4: Dosage calibration (next candidate)
    ├── C5: Spatial response matrix (design ready)
    ├── C6: Recipe and policy family comparison
    └── C7: Independent confirmation
```

**Parallel Development:** Both tasks receive equal priority but maintain separate:
- Data cohorts and quality gates
- Success criteria (2D vs 4D actions, contact dynamics)
- Budgets and schedules
- Run identities and evidence packages

### 1.3 Current Capabilities (Implemented)

#### PushT Infrastructure
- ✅ Simulation expert with spatial reset control
- ✅ ACT and Diffusion policy training with recovery
- ✅ 78-cell spatial response protocol (N9 design)
- ✅ Paired condition evaluation and statistical analysis
- ✅ Independent cohort design compiler with leakage prevention
- ✅ M1 paired-failure sampling prototype
- ✅ S1 empirical paper with completed N3-N8 experiments

#### CubePlace Infrastructure
- ✅ SO100/MuJoCo CubeLift/CubePlace environments
- ✅ Simulation expert with quality gates
- ✅ ACT training and closed-loop evaluation
- ✅ 64-episode bundle (40 train / 12 val / 12 test)
- ✅ Budget enforcement and microprofile validation
- ✅ C3 home pilot complete with hypothesis tracking
- ✅ Observation contract testing framework (P1/P2 primitives, R1/R2 contracts)

#### Shared Research Tools
- ✅ Frozen configuration and identity auditing
- ✅ Pause/resume with strict recovery verification
- ✅ Source trajectory SHA256 verification
- ✅ Cross-design validation (splits, seeds, resets)
- ✅ Cohort-level statistical inference with bootstrap
- ✅ Dedicate GPU enforcement (runtime.require_dedicated_gpu())

### 1.4 Critical Gaps (Not Yet Established)

**Evidence Gaps:**
- ❌ PushT N9 formal 7,800-episode spatial matrix (interrupted at 178/7,800)
- ❌ CubePlace home task capability (current: 0/4 closed-loop success)
- ❌ Independent demonstration cohorts (N10/C4)
- ❌ Reproducible intervention effect with multiple optimizer seeds
- ❌ Method effectiveness confirmation on held-out resets
- ❌ Novelty verification against existing literature
- ❌ Second-task transfer evidence

**Methodological Gaps:**
- ❌ Separation of data randomness from optimization randomness
- ❌ Strong baseline comparisons (uniform, balanced, failure-rate sampling)
- ❌ Ablation studies identifying essential components
- ❌ Mechanism evidence (visual attention, relational reasoning)
- ❌ Cost accounting (expert attempts, simulation steps, GPU hours)

---

## 2. Long-term Research Goals and Validation Levels

### 2.1 Effectiveness Hierarchy

| Level | Deliverable | Evidence Required | Upgrade Criteria |
|-------|-------------|-------------------|------------------|
| **L1-A** | Trustworthy measurement, failure taxonomy, strong baseline | Original records, frozen protocol, geometric consistency | Audit passes, recovery contract honored |
| **L1-B** | Runnable method prototype | No confirmation leakage, behavior tests pass, budget checks | Code review, synthetic input validation |
| **L1-C** | Reproducible candidate gain on development set | Multiple optimizer seeds, fixed budget, complete negatives | Development window only, preregistered endpoint |
| **L1-D** | Confirmed gain on independent cohort | Preregistered analysis, new cohort, unused resets | Statistical plan executed once, no post-hoc tuning |
| **L1-E** | Method paper readiness | Mechanism, cost, transfer, novelty verification | Related baselines, key ablations, second task or explicit boundary |

**Current Status:** 
- PushT: L1-B (prototype ready, awaiting N9 baseline closure)
- CubePlace: L1-A (measurement protocol ready, home capability not established)

### 2.2 Novelty Requirements

A valid L1 method paper requires differentiation from:

| Existing Work | Key Concept | Required Differentiation |
|---------------|-------------|--------------------------|
| **MimicGen** | Synthetic demonstration generation | Document when demonstrations are physical vs transformed; separate generation cost |
| **DataMIL** | Active data collection for failure modes | Compare budget allocation strategy; paired vs independent failure signal |
| **RECALL** | Reinforcement-guided data augmentation | Distinguish simulation expert from RL rollout; sample efficiency accounting |
| **Active Imitation** | Query selection for ambiguous states | Compare selection criterion (failure pairing vs uncertainty); expert cost model |
| **HAN/Equivariant Nets** | Spatial symmetry in networks | State if using representation change; control for architecture vs data effects |

**Verification Protocol:**
1. Literature search with explicit query terms and dates
2. Technical definition table contrasting assumptions
3. Ablation demonstrating that claimed novelty component contributes
4. Explicit statement of what is reused vs proposed

---

## 3. Primary Method Hypothesis: M1 Paired-Failure Acquisition

### 3.1 Core Hypothesis

**Claim:** Allocating expert demonstration budget based on paired home-success vs shift-failure rates improves spatial generalization more than uniform or failure-rate-only sampling.

**Mechanism:** Distinguishes "task fundamentally too hard" from "fails specifically when position changes", enabling targeted demonstration collection where spatial factors dominate.

### 3.2 Method Definition

For each spatial condition c with paired resets:
- n: valid paired resets
- h: home successes in pairs
- l: home success, shift failure (loss)
- g: home failure, shift success (gain)

**Paired sensitivity score:** Wilson upper confidence bound of l/h ratio

**Allocation strategy:**
1. Reserve minimum exploration quota per condition (prevent zero-shot)
2. Reserve home demonstration fraction (preserve base capability)
3. Distribute remaining budget by descending paired score
4. Update scores after each collection round (optional closed-loop variant)

**Implemented in:** `research/generalization/acquisition.py`

### 3.3 Required Comparisons (Fixed-Budget)

| Baseline | Purpose | Implementation Status |
|----------|---------|----------------------|
| **Random sampling** | Control for selection bias | ✅ Uniform prototype ready |
| **Spatial uniform** | Control for coverage | ✅ Balanced prototype ready |
| **Failure-rate only** | Isolate paired conditioning | ⚠️ Not yet implemented |
| **Full M1** | Complete method | ✅ Prototype ready |

**Ablations (after initial comparison):**
- Remove home reservation → test capability preservation
- Remove exploration quota → test robustness to sparse conditions
- Remove paired conditioning → collapse to failure-rate baseline
- Freeze allocation after first round → test closed-loop necessity

### 3.4 Cost Accounting

All comparisons must report:
- Expert attempt count (including rejected demonstrations)
- Qualified demonstration count
- Simulation planning steps
- Policy query count during evaluation
- GPU training time (active seconds)
- Wall-clock time (including overheads)

**Critical:** Cannot hide rejected demonstration cost or claim efficiency based on qualified episodes alone.

---

## 4. PushT Research Phases (N9-P5)

### Phase P0: Baseline Closure (N9 Completion)

**Status:** Interrupted at 178/7,800 episodes; resume ready and verified

**Objective:** Complete or bound the formal 78-cell spatial response matrix

**Work Items:**
1. Review interrupted run: `runs/n9_spatial_response_5703c375964a`
2. Decision point: Resume full matrix OR execute bounded partial with explicit documentation
3. Classify failures: home floor, target shifts, joint/image differences
4. Publish complete or bounded results; do not expand matrix to chase higher success rates

**Deliverables:**
- Complete N9 report with raw counts per cell
- Failure taxonomy by spatial condition and policy type
- Baseline success rates for M1 comparison anchoring
- Updated `reports/n9_[final|bounded]_20260925/`

**Exit Criteria:**
- Formal matrix complete OR explicit partial-matrix boundary documented
- All raw records audited against manifest
- Home capability floor and directional sensitivity quantified

**Timeline:** 1-2 weeks (depending on resume decision)

---

### Phase P1: Independent Cohort Pilot (N10)

**Status:** Design tools ready; no cohorts collected

**Objective:** Separate data randomness from optimization randomness using independent expert cohorts

**Design (from PILOT_DESIGN.json):**
- **Cohorts:** 3 independent (cohort_01, cohort_02, cohort_03)
- **Per-cohort pool:** 40 qualified episodes (24 home + 4×4 shifted positions ±20mm)
- **Per-student demonstrations:** 20 episodes
- **Allocation rules:** 2 (home-only vs balanced)
- **Optimizer seeds:** 2 per cohort/allocation (8101, 8102)
- **Training:** 5,000 updates × 12 students = 60,000 total updates
- **Evaluation:** 13 conditions × 100 resets × 12 students = 15,600 episodes
- **Primary endpoint:** balanced − home-only on four ±30mm untrained target positions

**Work Items:**
1. Execute bounded collection: max 54 expert attempts per cohort (30 home + 6×4 shifted)
2. Import attempt ledger and verify candidate pool selection
3. Train 12 students (3 cohorts × 2 allocations × 2 optimizer seeds)
4. Evaluate on development resets (124000-124099 range)
5. Analyze with cohort as replication unit

**Deliverables:**
- 3 independent cohort ledgers with complete attempt records
- 12 trained student policies with frozen identities
- 15,600 evaluation episodes with paired condition matching
- Cohort-level effect estimates with discrete dispersion
- `reports/n10_pilot_20260925/PILOT_RESULTS.json`

**Exit Criteria:**
- All three cohorts meet candidate pool quotas OR documented shortfall with reason
- Optimizer seeds use identical data IDs within cohort/allocation
- Primary endpoint computable for all cohorts
- Home preservation quantified

**Statistical Interpretation:**
- Three cohorts report point estimates and range; NOT sufficient for confirmation
- Used to design P4 confirmation sample size
- Bootstrap intervals shown only if N≥6 cohorts (display threshold, not validity guarantee)

**Timeline:** 2-3 weeks (collection + training + evaluation)

---

### Phase P2: M1 Method Development

**Status:** Prototype implemented; not yet tested with real data

**Objective:** Compare fixed-budget acquisition strategies on single development cohort

**Prerequisites:**
- P1 complete (establishes data/optimization separation capability)
- Acquisition checkpoint selected (from P1 or pre-specified)

**Design:**
- **Development cohort:** 1 dedicated cohort (not from P1 confirmation window)
- **Acquisition model:** Fixed checkpoint (not selected on confirmation performance)
- **Student optimizer seeds:** 2 independent (e.g., 8103, 8104)
- **Budget example:** 20 initial common + 20 additional expert attempts
- **Baselines:** Uniform random, spatial balanced, failure-rate only, M1 full
- **Evaluation:** Independent development resets

**Work Items:**
1. Select or train acquisition checkpoint on development data only
2. Execute evaluation to compute paired scores (require h≥5 competence threshold)
3. Generate allocation proposals for each strategy
4. Collect demonstrations per proposal (preserve all attempt records)
5. Train students with identical optimizer seeds across strategies
6. Evaluate on same development resets with paired condition matching
7. Compute primary endpoint: shifted position success rate gain
8. Document home performance preservation or loss

**Deliverables:**
- Acquisition scores and allocation tables for each strategy
- Complete cost breakdown (attempts, qualified, simulation steps, GPU time)
- Paired condition success rates per strategy
- Effect estimates with optimizer-seed averaging
- `reports/m1_development_20260926/METHOD_COMPARISON.json`

**Exit Criteria:**
- All strategies execute with identical budget and evaluation protocol
- M1 shows stable advantage over uniform/balanced OR negative result documented
- Home preservation verified OR explicit degradation quantified
- At most 2 documented rule revisions during development

**Stopping Rule:**
- If two development rounds show no advantage over strong baselines → document failure analysis
- Consider simplified method OR switch to M2 (relational representations)
- Do not rename or claim novelty for components that don't contribute

**Timeline:** 2-4 weeks (acquisition + collection + training + comparison)

---

### Phase P3: Ablation and Mechanism

**Status:** Not started; depends on P2 showing positive signal

**Objective:** Identify essential method components and quantify contributions

**Design:**
- Same development cohort as P2
- Same optimizer seeds
- Single-factor variations of successful M1 configuration

**Ablations:**
- Remove home reservation
- Remove exploration quota
- Remove paired conditioning (collapse to failure-rate)
- Freeze allocation after round 1 (test closed-loop benefit)

**Work Items:**
1. Select minimal ablation set based on P2 observations
2. Execute each ablation with matched budget
3. Quantify component contribution
4. Test necessity (does removing it harm performance?)

**Deliverables:**
- Component contribution table
- Interaction effects (if any component changes another's value)
- Simplified method if ablation shows complexity doesn't help
- `reports/m1_ablation_20260927/ABLATION_RESULTS.json`

**Exit Criteria:**
- Each claimed component shows incremental benefit
- Unnecessary complexity removed
- Mechanism hypothesis supported or revised

**Timeline:** 2-3 weeks

---

### Phase P4: Independent Confirmation

**Status:** Not started; requires P2/P3 success

**Objective:** Validate method effectiveness on held-out cohorts and resets

**Design (to be finalized based on P1-P3 results):**
- **Confirmation cohorts:** 3-6 new cohorts (unused in development)
- **Confirmation resets:** Separate seed range (128000-128199 reserved)
- **Frozen method:** Configuration locked before confirmation
- **Primary endpoint:** Pre-registered from P1 observations
- **Minimum meaningful effect:** e.g., ≥5pp improvement on shifted, ≤5pp home loss
- **Analysis plan:** Written before seeing confirmation results

**Work Items:**
1. Finalize confirmation design based on P1 effect size and dispersion
2. Pre-register method, endpoint, sample size, analysis
3. Collect confirmation cohorts (bounded expert attempts)
4. Train students with frozen method
5. Evaluate on confirmation resets
6. Execute pre-registered analysis ONCE
7. Report result (supportive or non-supportive)

**Deliverables:**
- Pre-registration document with design justification
- Confirmation cohort ledgers
- Primary endpoint result with cohort-level inference
- Secondary endpoints (home preservation, cost)
- `reports/m1_confirmation_20260928/CONFIRMATION_REPORT.md`

**Exit Criteria:**
- Pre-registered analysis executed without modification
- Result interpreted at cohort level (not cherry-picked optimizer seeds)
- Negative result documented if confirmation doesn't support hypothesis
- Conclusion level clearly stated (L1-D if confirmed, lower if not)

**Outcome Handling:**
- **Supportive:** Advance to P5 (scope and transfer)
- **Non-supportive:** Downgrade conclusion, publish negative result, consider alternative method
- **Cannot:** Modify method and re-read same confirmation set

**Timeline:** 2-4 weeks

---

### Phase P5: Scope, Transfer, and Method Paper

**Status:** Not started; requires P4 confirmation

**Objective:** Establish method boundaries, cross-task evidence, and publication readiness

**Work Items:**
1. **Second task application:** Execute CubePlace with frozen PushT method principles
2. **Failure boundary:** Identify conditions where method doesn't help
3. **Novelty verification:** Complete literature comparison table
4. **Ablation of related work:** Compare to DataMIL, RECALL variants if feasible
5. **Cost-benefit analysis:** Document efficiency claims with complete accounting
6. **Code release preparation:** Clean, document, license
7. **Data release preparation:** Cohort ledgers, policies, analysis scripts

**Deliverables:**
- Cross-task transfer results or explicit boundary documentation
- Complete novelty differentiation table
- Method paper draft (separate from S1)
- Code repository with reproduction instructions
- `papers/l1_method_20260929/`

**Exit Criteria:**
- Transfer evidence OR explicit task-dependency statement
- Novelty claims supported by differentiation and ablation
- Complete cost accounting (not hiding rejected demonstrations)
- Ready for external review

**Timeline:** 3-6 weeks

---

## 5. CubePlace Research Phases (C3-C7)

### Phase C3: Home Task Capability Establishment

**Status:** H1/H2/H3 hypotheses rejected; R3 and C4 paths open

**Completed Work (2026-09-24):**
- ✅ C3 home pilot: 0/4 closed-loop success with x-offset cohort
- ✅ Validation dx motion amplitude only 0.20% of target (gate: 25%)
- ✅ H1 (label sparsity) rejected: labels present but output amplitude negligible
- ✅ H2 (input contract missing horizontal reference) rejected via R2: explicit goal position added, dx amplitude still 0.25%
- ✅ H3 (chunk averaging) rejected via P2 primitives
- ✅ Current hypothesis: dy is near-constant (bias sufficient), dx requires cube localization from pixels where cube is small and often occluded by arms

**Next Steps (Two Paths - Require Explicit Authorization):**

#### Path R3: Object Position Observable
**Hypothesis:** Adding explicit object planar position to observation.state will enable dx learning

**Design:**
- Same cohort as C3 home pilot
- Same recipe, same optimizer seed (875201)
- Augment observation.state with object (x,y) from simulator_geometry
- Same pre-registered gates: dx amplitude ≥0.25, home closed-loop >0

**Rationale:** Parallels goal position (already in state); tests if cube visibility is bottleneck

**Risk:** Single optimizer seed cannot distinguish hypothesis failure from seed/dosage insufficiency

**Deliverable:** R3 experiment report with pre-registered gate results

---

#### Path C4: Dosage Calibration
**Hypothesis:** Current demonstration count insufficient for base task learning

**Design (from C4_Dose_Matrix preparation):**
- Same x-offset cohort type
- Same optimizer seed (875201) for comparability
- Nested dosage: 4, 8, 12 qualified demonstrations
- Same recipe (1000 updates, development_only limit)
- Same evaluation resets

**Rationale:** Tests if amplitude issue is data-limited before changing observation contract

**Cost:** 3× training runs, additional collection if pool insufficient

**Deliverable:** Dosage curve with motion amplitude and closed-loop metrics

---

**Decision Point:** User must choose R3 (observation hypothesis) OR C4 (dosage hypothesis) before proceeding.

**Timeline:** 1-2 weeks per path

---

### Phase C4: Independent Cohort and Dosage

**Status:** Design ready; awaits C3 resolution and authorization

**Objective:** Establish reproducible home capability with cohort replication and dosage calibration

**Prerequisites:**
- Home capability signal established (>0 closed-loop success)
- Observation contract validated

**Design:**
- **Cohorts:** 3 independent CubePlace expert collections
- **Dosage levels:** Nested (e.g., 4, 8, 16, 32 demonstrations)
- **Optimizer seeds:** 2-3 per cohort/dosage
- **Training exposure:** Fixed update count vs equal data exposure (decide based on C3/C4 results)
- **Evaluation:** Home resets + diagnostic contact/lift/place milestones

**Work Items:**
1. Collect 3 independent home cohorts with bounded attempt budgets
2. Quality gate verification (grasp success, lift height, placement stability)
3. Train nested dosage levels with multiple optimizer seeds
4. Evaluate with milestone tracking (contact, lift, transport, release, stable)
5. Analyze dosage-response curve
6. Establish practical home competence threshold

**Deliverables:**
- 3 independent CubePlace cohort ledgers
- Dosage-response curves with cohort replication
- Home success rate floor and variance
- Stage-specific failure taxonomy
- `reports/c4_cubeplace_dosage_20260927/DOSAGE_RESULTS.json`

**Exit Criteria:**
- Reproducible home success >0 across cohorts OR documented ceiling with evidence
- Dosage curve shows saturation OR monotonic improvement within budget
- No data quality issues preventing learning
- Failure taxonomy actionable (vision, planning, control)

**Timeline:** 2-4 weeks

---

### Phase C5: Spatial Response Matrix

**Status:** Feasibility checker and analysis tools ready; awaits C4 completion

**Objective:** Measure CubePlace spatial sensitivity across object, goal, and combined shifts

**Prerequisites:**
- C4 home capability ≥ practical threshold (e.g., 30%)
- Observation/action contract validated
- Feasibility pre-check for shifted conditions (reachability, visibility, contact)

**Design:**
- **Spatial factors:** Object position, goal position, combined shifts
- **Shift magnitudes:** Task-appropriate (e.g., ±30mm, ±50mm for 3D task)
- **Evaluation:** Fixed policy per cell, paired resets for home vs shifted
- **Cost accounting:** 4D action evaluation more expensive than 2D PushT

**Work Items:**
1. Run C5 feasibility checker on candidate spatial grid
2. Design CubePlace-specific spatial matrix (not copying PushT 37-cell directly)
3. Train reference policies on home data
4. Evaluate on spatial grid with milestone tracking
5. Compute paired condition effects
6. Classify failure modes by spatial factor

**Deliverables:**
- CubePlace spatial response matrix with raw counts
- Paired home vs shift success rates
- Stage-specific failure analysis (does cube pickup fail or placement?)
- Spatial sensitivity taxonomy
- `reports/c5_cubeplace_spatial_20260928/SPATIAL_MATRIX.json`

**Exit Criteria:**
- All feasible cells evaluated with matched resets
- Infeasible cells documented with reason (not deleted as "too hard")
- Spatial factors separated (object, goal, combined)
- Home performance floor maintained or explained

**Timeline:** 2-4 weeks (depends on matrix size and evaluation cost)

---

### Phase C6: Recipe, Policy Family, and Mechanism

**Status:** Not started; depends on C5 showing spatial effect

**Objective:** Isolate confounds and test architectural alternatives (only if residual questions exist)

**Work Items (conditional):**
1. **Recipe sensitivity:** Same data, vary update schedule/count (only if C4 shows dosage sensitivity)
2. **Policy family:** Diffusion policy on same CubePlace data (only if ACT shows weakness)
3. **Observation ablation:** Remove wrist camera, remove proprioception (only if mechanism unclear)
4. **Action space:** End-effector vs joint control (only if control is bottleneck)

**Critical Principle:** Each comparison changes ONE factor; keep data, budget, and evaluation fixed

**Deliverables:**
- Single-factor comparison table
- Cost accounting per policy family
- Mechanism evidence (attention maps, failure mode shifts)
- `reports/c6_cubeplace_mechanism_20260929/MECHANISM_ANALYSIS.md`

**Exit Criteria:**
- Only comparisons addressing observed gaps executed
- No simultaneous architecture + data + training changes
- Negative results preserved

**Timeline:** 2-3 weeks (only if needed)

---

### Phase C7: Independent Confirmation

**Status:** Statistical tools ready; awaits C4-C6 completion

**Objective:** Validate CubePlace findings on held-out cohorts and resets

**Design (parallel to PushT P4):**
- Independent confirmation cohorts
- Held-out evaluation resets
- Pre-registered analysis plan
- Frozen method configuration

**Work Items:**
1. Pre-register CubePlace confirmation design
2. Collect confirmation cohorts
3. Train with frozen configuration
4. Evaluate on held-out resets
5. Execute pre-registered analysis ONCE
6. Report supportive or non-supportive result

**Deliverables:**
- CubePlace confirmation pre-registration
- Confirmation results with cohort-level inference
- Updated conclusion level (L1-D if confirmed)
- `reports/c7_cubeplace_confirmation_20260930/CONFIRMATION_REPORT.md`

**Exit Criteria:**
- Pre-registered analysis executed without modification
- Cross-task consistency or task-dependency documented
- Ready for combined L1 method paper

**Timeline:** 2-4 weeks

---

## 6. Cross-Task Integration and Method Paper

### 6.1 Integration Principles

**When to Integrate:**
- Both PushT (P4) and CubePlace (C7) have independent confirmation results
- Both tasks have complete failure taxonomies
- Cost models are complete for both tasks

**What to Compare:**
- Direction of intervention effect (does paired-failure help in both tasks?)
- Boundary conditions (when does method fail?)
- Cost efficiency (demonstrations per success point gained)

**What NOT to Claim:**
- Merged success rates across tasks (different action spaces, contact dynamics)
- Same optimizer seed = same physical state across simulators
- Cross-task transfer without explicit transfer experiment

### 6.2 Method Paper Structure

**Title Example:** "Paired-Failure Acquisition for Spatial Generalization in Robotic Manipulation"

**Sections:**
1. **Introduction**
   - Spatial generalization problem
   - Existing approaches and gaps
   - Contributions summary

2. **Related Work**
   - DataMIL, RECALL, MimicGen, Active Imitation Learning
   - Novelty differentiation table
   - Spatial representation methods (HAN, Equivariant nets)

3. **Method**
   - Paired-failure score definition
   - Allocation strategy with home reservation and exploration quota
   - Cost model (attempts, not just qualified demonstrations)

4. **Experimental Design**
   - Independent cohort protocol
   - PushT and CubePlace task descriptions
   - Baseline comparisons
   - Pre-registration approach

5. **Results**
   - Development phase findings (P2/C4-C5)
   - Ablation studies (P3/C6)
   - Confirmation results (P4/C7)
   - Cross-task comparison

6. **Discussion**
   - Mechanism interpretation
   - Failure boundaries
   - Cost-benefit analysis
   - Limitations

7. **Conclusion**
   - Validated method summary
   - Applicability scope
   - Future work

**Supplementary Materials:**
- Complete cohort ledgers
- Analysis code
- Trained policy checkpoints (if size permits)
- Reproduction instructions

### 6.3 Publication Venue Considerations

**Target Venues:**
- CoRL (Conference on Robot Learning)
- ICRA (International Conference on Robotics and Automation)
- RSS (Robotics: Science and Systems)
- IEEE RA-L with ICRA presentation

**Differentiation from S1:**
- S1: Empirical phenomenon description (Nature structure)
- L1: Validated method with reproducibility and transfer evidence

---

## 7. Resource Planning and Constraints

### 7.1 GPU and Rendering Resources

**Constraint:** All GPU and rendering work SERIAL (no parallel execution)

**Estimated Budgets (Preliminary - Require Measurement):**

#### PushT Estimates
- **P1 (N10 Pilot):** 15,600 evaluations × 6.31s = 27.3h eval + training (~10-15h) + collection (~2-4h) ≈ **40-45h active**
- **P2 (M1 Development):** 4 strategies × (collection + training + eval) ≈ **30-40h active**
- **P3 (Ablation):** 4 ablations × (training + eval) ≈ **20-30h active**
- **P4 (Confirmation):** 6 cohorts × (collection + training + eval) ≈ **60-80h active**
- **Total PushT:** ~150-195h active ≈ **6-8 days continuous GPU**

#### CubePlace Estimates
- **C3 Resolution (R3 or C4):** 1-3 runs × 1000 updates ≈ **1-3h active**
- **C4 (Dosage):** 3 cohorts × 4 dosages × 2 seeds × 1-2h ≈ **48-96h active**
- **C5 (Spatial Matrix):** Depends on grid size; if 30 cells × 100 resets × 8s/episode × 6 models ≈ **40h active**
- **C6 (Mechanism):** 3-4 comparisons × 10-20h ≈ **30-80h active**
- **C7 (Confirmation):** 3-6 cohorts × 15-25h ≈ **45-150h active**
- **Total CubePlace:** ~164-329h active ≈ **7-14 days continuous GPU**

**Combined Estimate:** 13-22 days continuous GPU time, spread over 3-6 calendar months

**Risk Mitigation:**
- Measure actual throughput early (P1/C4) and revise estimates
- Budget overrun triggers explicit design revision, not silent extension
- Pause points between phases for replanning

### 7.2 Data Storage

**Estimated Storage:**
- Trajectory JSON: ~100-200 MB per 1000 episodes
- Model checkpoints: ~500MB per policy
- Evaluation videos (optional): ~1-5 GB per campaign
- Total estimate: **50-100 GB** for complete L1 program

**Management:**
- Keep raw trajectories and final checkpoints
- Intermediate checkpoints: retain for recovery, prune after phase completion
- Videos: sample only, not exhaustive recording

### 7.3 Human Time

**Agent Development/Oversight:** ~2-4 hours per phase for:
- Review pre-registration and design
- Approve execution start (formal launches)
- Interpret results and decide next phase
- Review deliverable reports

**Total Human Time:** ~30-50 hours over 3-6 months (mostly oversight, not manual execution)

---

## 8. Risk Management and Stopping Conditions

### 8.1 Technical Risks

| Risk | Mitigation | Stopping Condition |
|------|-----------|-------------------|
| **Home capability floor too low** | C4 dosage calibration; observation contract testing | If home <10% after dosage+observation fixes → document task difficulty, consider CubeLift subtask |
| **No spatial sensitivity** | Verify task has genuine spatial variation in success rate | If spatial matrix shows uniform failure → not a generalization problem, task is too hard |
| **M1 no better than uniform** | Document negative result; try M2 (relational) | Two development rounds without signal → publish negative result, don't rename |
| **Optimizer seed variance too high** | Increase seed count; reduce variance sources | If 5+ seeds still show inconsistent direction → method unstable, document limitation |
| **Confirmation non-supportive** | Downgrade conclusion level; publish negative | Cannot re-tune and re-read confirmation set; must use held-out data for new hypothesis |
| **Resource overrun** | Revise design with explicit scope reduction | 2× budget exceeded triggers re-evaluation of phase feasibility |

### 8.2 Scientific Risks

| Risk | Mitigation | Stopping Condition |
|------|-----------|-------------------|
| **Novelty insufficient** | Early literature review; differentiation table | If method reduces to known combination → downgrade novelty claim, focus on cross-task evidence |
| **Effect size too small** | Pre-register minimum meaningful improvement | <5pp gain not worth complexity → simplify or abandon |
| **Task-specific overfitting** | Require second task transfer | Both tasks fail → method not general, document boundary |
| **Cost too high for benefit** | Complete cost accounting including rejected attempts | If 10× expert cost for 5pp gain → document efficiency limitation |

### 8.3 Decision Rules

**Proceed to Next Phase IF:**
- Current phase deliverables meet exit criteria
- No blocking technical issues
- Resource budget allows
- User authorization obtained

**Revise Plan IF:**
- Two consecutive negative results in development
- Resource consumption 2× estimate
- New information changes assumptions

**Stop Branch IF:**
- Method fundamentally ineffective after two hypothesis iterations
- Cost unsustainable relative to benefit
- Task capability floor prevents meaningful spatial experiments

**Important:** Stopping a branch is a valid outcome. Negative results are publishable contributions.

---

## 9. Timeline and Milestones

### 9.1 Optimistic Path (Both Tasks Successful)

| Month | PushT Phase | CubePlace Phase | Joint Activities | Key Milestones |
|-------|------------|-----------------|------------------|----------------|
| **Month 1** | P0: N9 completion<br>P1: N10 pilot start | C3: R3 or C4 execution<br>C4: Dosage start | Literature review | N9 baseline closed<br>CubePlace home >0 |
| **Month 2** | P1: N10 completion<br>P2: M1 development start | C4: Dosage completion<br>C5: Spatial matrix start | Cross-task design alignment | N10 pilot complete<br>CubePlace dosage curve |
| **Month 3** | P2: M1 completion<br>P3: Ablation start | C5: Spatial completion<br>C6: Mechanism start | Novelty differentiation | M1 development signal<br>CubePlace spatial matrix |
| **Month 4** | P3: Ablation completion<br>P4: Confirmation design | C6: Mechanism completion<br>C7: Confirmation design | Pre-registration | Both confirmations designed |
| **Month 5** | P4: Confirmation execution | C7: Confirmation execution | Cross-task comparison | Both confirmations complete |
| **Month 6** | P5: Scope and transfer | P5: Method paper integration | L1 paper drafting | Method paper submitted |

**Total Duration:** 6 months (optimistic, assumes no major setbacks)

### 9.2 Realistic Path (With Iterations and Pivots)

| Quarter | Main Activities | Expected Challenges | Contingencies |
|---------|----------------|-------------------|---------------|
| **Q1 (Months 1-3)** | N9 completion, N10 pilot, C3-C4 dosage, initial M1 | CubePlace home capability, M1 first attempt may fail | C4 extended dosage, M1 revision, possible M2 pivot |
| **Q2 (Months 4-6)** | M1 development completion, ablations, C5 spatial matrix | Resource constraints, optimizer variance | Reduce confirmation cohort count, simplify spatial grid |
| **Q3 (Months 7-9)** | Confirmations, second-task transfer | Confirmation may not support, transfer may fail | Document boundaries, publish negative results, scope reduction |
| **Q4 (Months 10-12)** | Method paper writing, code release, submission | Novelty concerns, reviewer feedback | Reframe contribution, emphasize reproducibility and negative results |

**Total Duration:** 9-12 months (realistic, includes iterations)

### 9.3 Key Milestones and Go/No-Go Decisions

| Milestone | Criteria | Go Decision | No-Go Response |
|-----------|----------|-------------|----------------|
| **M1: N9 Baseline Closed** | Complete or bounded results published | → P1 N10 Pilot | Document partial results, continue with bounded baseline |
| **M2: CubePlace Home >0** | At least one config shows closed-loop success | → C4 Dosage | Pivot to CubeLift subtask or observation/action debugging |
| **M3: N10 Pilot Complete** | 3 cohorts with data/optimization separation | → P2 M1 Development | Reduce to 2 cohorts, adjust confirmation plan |
| **M4: M1 Development Signal** | M1 > uniform baseline consistently | → P3 Ablation | Try M2 relational method OR document negative result |
| **M5: CubePlace Spatial Sensitivity** | Spatial matrix shows position-dependent success | → C6 Mechanism | Document uniform difficulty, reconsider task |
| **M6: Both Confirmations Complete** | P4 and C7 executed per pre-registration | → P5 Method Paper | Downgrade claims, publish negative results, document boundary |

---

## 10. Deliverables and Documentation

### 10.1 Phase Deliverables

Each phase produces:
1. **Pre-phase Design Document:** Frozen configuration, pre-registered endpoints, budget
2. **Execution Log:** Run manifest, identity audit, resource consumption
3. **Raw Results:** Episode records, trajectories, checkpoint SHAs
4. **Analysis Report:** Statistical results, figures, interpretation
5. **Decision Document:** Next phase recommendation or stopping rationale

**Location:** `reports/[phase_name]_[date]/`

### 10.2 Cumulative Documentation

**Research Program Tracking:**
- `plans/RESEARCH_TRACKS.json` - Machine-readable status
- `docs/RESEARCH_TRACKS.md` - Human-readable summary
- `plans/20260925_comprehensive_research_plan/` - This document

**Evidence Packages:**
- `reports/l1_evidence_bundle_[date]/` - Cumulative evidence at each milestone
- Cross-references to all raw data and analysis code

**Reproducibility:**
- `research/generalization/` - Method implementation
- `tests/test_generalization*.py` - Verification tests
- `papers/l1_method_[date]/` - Final method paper

### 10.3 Reporting Standards

**All Experimental Reports Must Include:**
1. **Identity:** Run SHA, configuration hash, code version, data version
2. **Resources:** GPU time, wall-clock time, attempt counts, storage
3. **Raw Counts:** Successes, failures, invalids (not just percentages)
4. **Negative Results:** Failed attempts, rejected demonstrations, crashed runs
5. **Reproducibility:** Seeds, hyperparameters, evaluation protocol
6. **Limitations:** What was not tested, what assumptions were made

**Forbidden:**
- Reporting only successful runs
- Cherry-picking best optimizer seed
- Post-hoc endpoint changes
- Claiming learning from validation loss alone
- Merging development and confirmation windows

---

## 11. Success Criteria and Conclusion Levels

### 11.1 L1 Research Program Success

**Minimum Success (L1-C):** 
- Reproducible candidate gain on development set
- Complete negative results for non-working approaches
- Clear failure boundary documentation

**Target Success (L1-D):**
- Independent confirmation of method effectiveness
- Reproducible across multiple cohorts
- Cross-task consistency or documented task-dependency

**Aspirational Success (L1-E):**
- Method paper accepted at top-tier venue
- Code and data released
- Independent reproduction by external researchers

### 11.2 Per-Task Success Criteria

#### PushT Success
- ✅ N9 spatial baseline complete (or bounded with justification)
- ✅ Independent cohorts with data/optimization separation
- ✅ M1 or validated alternative method showing development signal
- ✅ Confirmation on held-out cohorts and resets
- ✅ Complete cost accounting and ablation studies

#### CubePlace Success
- ✅ Home task capability >30% (or documented ceiling)
- ✅ Spatial response matrix showing position-dependent performance
- ✅ Dosage and recipe calibration
- ✅ Independent confirmation
- ✅ Failure taxonomy by manipulation stage

### 11.3 Method Paper Success

**Core Requirements:**
- Novel, reproducible method with independent validation
- Cross-task evidence or explicit boundary
- Differentiation from existing work with ablations
- Complete cost accounting
- Open-source implementation

**Publication Quality:**
- Clear writing with minimal jargon
- Complete experimental details for reproduction
- Honest reporting of negative results and limitations
- Appropriately scoped claims

---

## 12. Contingency Plans

### 12.1 If CubePlace Home Capability Remains Zero

**Diagnostic Path:**
1. Decompose into CubeLift subtask (simpler: just lift, no placement)
2. Test observation contract thoroughly (R3 object position, visual attention)
3. Verify action space (end-effector vs joint, continuous vs discretized)
4. Check for simulator/policy interface bugs (contact forces, collision detection)

**Pivot Options:**
- Focus L1 method paper on PushT only, document CubePlace as negative case
- Use CubeLift as second task instead of CubePlace
- Accept CubePlace as engineering challenge, defer to future work

### 12.2 If M1 Shows No Advantage

**Alternative Methods:**
- **M2 Relational Representations:** Goal-relative actions, object-centric representations
- **Simplified M1:** Remove paired conditioning, keep only failure-rate weighting
- **Baseline Enhancement:** Demonstrate that simple uniform allocation with sufficient dosage works

**Publication Path:**
- Negative result paper: "When Does Paired-Failure Acquisition Help? An Empirical Study"
- Focus on reproducibility, strong baselines, and failure boundary documentation

### 12.3 If Resources Insufficient

**Scope Reductions (in priority order):**
1. Reduce confirmation cohort count (6 → 3)
2. Reduce spatial matrix resolution (78 cells → 30 cells)
3. Reduce optimizer seed replication (3 → 2)
4. Sequential task completion (PushT first, then CubePlace)
5. Single-task L1 paper instead of cross-task

**Do NOT:**
- Lower quality gates to fit budget
- Skip confirmation phase
- Merge development and confirmation windows
- Hide cost by omitting failed attempts

### 12.4 If Novelty Challenges Arise

**Response:**
- Reframe as reproducibility study with strong baselines
- Emphasize cross-task evidence and failure boundaries
- Focus on negative results that rule out plausible hypotheses
- Target venues that value empirical rigor over novelty claims

---

## 13. Integration with Existing Project Guidelines

### 13.1 Alignment with AGENTS.md Workflow

This plan follows the established project conventions:
- ✅ S1/L1 track separation maintained
- ✅ Read-before-plan workflow (RESEARCH_TRACKS.json entry point)
- ✅ Explicit authorization required for formal launches
- ✅ Frozen configuration and identity auditing
- ✅ No modification of lerobot or doastra outside projects
- ✅ Serial GPU/rendering resource usage
- ✅ Development/confirmation window separation
- ✅ Evidence-driven conclusion levels

### 13.2 OpsPipeline Skill Usage

**When to Use:**
- Long-running campaigns (P1 N10, P4 confirmation, C4-C7)
- Multi-stage experiments with gates between stages
- Resource-intensive evaluation matrices

**Not Required For:**
- Short development tests (<1 hour)
- Single-run experiments
- Offline analysis and reporting

**Integration:**
- OpsPipeline provides execution framework
- This plan provides scientific design and stopping rules
- Combined: reproducible, auditable research execution

### 13.3 Version Control and Collaboration

**Git Workflow:**
- Development on feature branches
- Merge to main after phase completion and review
- Tag releases at major milestones (N9 complete, M1 confirmed, etc.)
- Do NOT commit large model checkpoints (use separate storage)

**Handoff Documentation:**
- Each phase produces handoff document for next phase
- Include: what was done, what worked/didn't, next decisions needed
- Enable session-to-session continuity

---

## 14. Open Questions and Future Decisions

### 14.1 Decisions Required Before Phase Starts

**Immediate (Week 1):**
- [ ] Resume full N9 or execute bounded partial?
- [ ] CubePlace: R3 (observation) or C4 (dosage) first?

**Month 1:**
- [ ] N10 cohort collection attempt budget (54 per cohort acceptable?)
- [ ] M1 development cohort selection (new or from N10?)

**Month 2:**
- [ ] Confirmation sample size (3 vs 6 cohorts trade-off)
- [ ] CubePlace spatial grid resolution (how many cells?)

**Month 3:**
- [ ] Transfer experiment design (CubePlace → PushT or vice versa?)
- [ ] Method paper target venue (CoRL vs ICRA vs RSS?)

### 14.2 Research Questions to Refine

1. **Minimum meaningful effect size:** What improvement justifies method complexity?
2. **Competence threshold for acquisition:** What h value (home success pairs) is sufficient?
3. **Confirmation power:** How many cohorts needed for 80% power at 5pp effect?
4. **Cross-task generality:** Should transfer use same hyperparameters or task-specific tuning?

### 14.3 Technical Investigations

1. **Observation contract:** Is visual information sufficient or do we need explicit geometry?
2. **Action space:** Should CubePlace use end-effector or joint actions?
3. **Temporal credit:** Does paired failure at episode level miss within-episode failure modes?
4. **Simulator fidelity:** Do simulation expert demonstrations transfer to real robots?

---

## 15. Conclusion and Next Actions

### 15.1 Summary

This comprehensive research plan provides a **structured, evidence-driven path** to achieving L1 long-term research goals:

1. **Two parallel first-class tasks** (PushT and CubePlace) with independent validation
2. **Hierarchical evidence levels** (L1-A through L1-E) with clear upgrade criteria
3. **Primary method hypothesis** (M1 paired-failure acquisition) with fallback (M2 relational)
4. **Rigorous experimental design** including independent cohorts, pre-registration, and confirmation
5. **Complete resource planning** with realistic timelines and contingencies
6. **Strong baseline comparisons** and novelty differentiation
7. **Honest negative result handling** without post-hoc tuning

**Estimated Timeline:** 6-12 months (optimistic to realistic)  
**Estimated Resources:** 13-22 days GPU time, 50-100 GB storage  
**Deliverable:** L1 method paper with reproducible code and data

### 15.2 Immediate Next Actions (Week 1)

**User Decisions Required:**
1. **N9 Resumption:** Resume full 7,800-episode matrix OR execute bounded partial with explicit scope?
2. **CubePlace Path:** Execute R3 (observation contract) OR C4 (dosage calibration) first?

**Agent Actions (After Authorization):**
1. Review interrupted N9 run and prepare resumption OR bounded execution plan
2. Prepare selected CubePlace path (R3 or C4) with frozen configuration
3. Update project status tracking in RESEARCH_TRACKS.json
4. Begin PushT N10 cohort collection design refinement

### 15.3 Success Probability Assessment

**Optimistic Scenario (30% probability):**
- All phases execute smoothly
- M1 shows strong signal in development and confirms
- Both tasks show consistent spatial generalization
- Method paper accepted at top venue
- **Outcome:** L1-E (method paper ready)

**Realistic Scenario (50% probability):**
- Some phases require iteration (M1 revision, CubePlace observation debugging)
- Confirmation shows modest but reproducible effect
- Cross-task evidence partial (one task stronger)
- Method paper requires revision or venue adjustment
- **Outcome:** L1-D (confirmed method with documented boundaries)

**Challenging Scenario (20% probability):**
- CubePlace home capability difficult to establish
- M1 requires pivot to M2 or simplification
- Confirmation mixed or non-supportive
- Resource constraints force scope reduction
- **Outcome:** L1-C (development results) + valuable negative results

**All scenarios produce publishable contributions.** The research is designed to generate value even when hypotheses are not supported.

### 15.4 Alignment with Project Vision

This plan advances the project's core mission:
- **Scientific Rigor:** Pre-registration, independent validation, honest reporting
- **Reproducibility:** Frozen configurations, complete documentation, open-source release
- **Practical Impact:** Methods that could improve real robot learning efficiency
- **Knowledge Contribution:** Understanding when and why spatial generalization methods work

The plan respects project boundaries:
- Maintains S1/L1 separation
- Requires explicit authorization for formal launches
- Preserves evidence integrity
- Documents negative results

**This document serves as the scientific and operational foundation for L1 long-term research. Execution requires phase-by-phase user authorization, with this plan providing the roadmap and decision framework.**

---

## Document Control

**Version:** 1.0  
**Date:** 2026-09-25  
**Author:** ZCode Agent (on behalf of user)  
**Status:** Planning Document - Not an Execution Authorization  
**Next Review:** After P0 (N9) and C3 resolution (R3 or C4)  

**Related Documents:**
- [RESEARCH_TRACKS.json](../RESEARCH_TRACKS.json)
- [PushT Long-term Program](../20260922_long_term_generalization/RESEARCH_PROGRAM.md)
- [CubePlace First-Class Program](../../extensions/manipulation_lab/plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md)
- [S1 Completed Manuscript](../../papers/20260922_nature_structure/README.md)

**Changelog:**
- 2026-09-25: Initial comprehensive plan created, integrating PushT and CubePlace parallel tracks
