# Spatial Generalization, Demonstration Coverage, and Execution-Mode Sensitivity in Robotic PushT

**Authors and affiliations:** To be completed by the authors.

> Completed-study edition dated 2026-09-17. All nine students and both execution modes are complete. The full campaign has a COMPLETE terminal and passed the offline suite verifier. This is an empirical research manuscript, not a claim that spatial generalization has been solved.

## Abstract

We examine spatially conditional policy performance, demonstration allocation, and execution-mode sensitivity in a MuJoCo robotic PushT task. Existing ACT and Diffusion Policy checkpoints are tested under controlled translations, separating exploration from new-seed paired confirmation. An automated simulation expert supplies quality-gated data for three ACT demonstration-selection rules—home-only, random, and balanced—with 20 demonstrations and three training runs per rule. The completed student study contains 23400 planned rollouts, including 23112 valid outcomes, across A0 and A2 execution modes. Under A0, mean condition-macro success at ±30 mm is 7.94%, 10.96%, and 10.71% for home-only, random, and balanced selection; under A2 the corresponding values are 6.70%, 8.78%, and 8.61%. Reference-position success remains limited: 26.19–33.33% under A0 and 16.67–23.81% under A2. Matched-run coverage contrasts vary in sign, and A0 has higher overall condition-macro success than A2 for seven of the nine selected checkpoints. These complete results do not establish a stable balanced-allocation advantage. They complement local historical-checkpoint confirmation, where Diffusion achieved 70/100 successes at a +20 mm goal translation compared with 22/100 and 29/100 for ACT A0 and A2. The evidence supports spatially conditional policy behavior and motivates separating learning, data realization, checkpoint selection, and execution effects. It does not establish architecture-wide superiority, equivalence of allocation rules, or a continuous reliable workspace.

**Keywords:** imitation learning; action chunking; diffusion policy; spatial generalization; simulation expert; demonstration coverage

## 1 Introduction

Visuomotor imitation policies map images and robot state to actions, reducing the need to hand-code controllers for contact-rich interactions. Action chunking and action-distribution modeling provide different routes to sequence generation. Success at a reference configuration, however, is a different question from success after the object or goal has moved. In pushing tasks, absolute and relative geometry among the goal, object, robot, and cameras affects both observations and feasible actions. Evaluation based on a single reference position or a small set of random initial states can therefore conceal conditional failure.

This project initially examined execution cost and task success for ACT and Diffusion. Subsequent spatial scans showed that policy ordering varied with the direction and object of the perturbation, and that both policies could fall below their reference performance at larger offsets. We therefore focus on conditional evaluation: which measured positions remain successful, where the evaluated policies differ, and whether demonstration coverage is associated with student performance under a fixed demonstration budget.

We keep two evidence streams separate. The first evaluates existing frozen checkpoints and supports behavioral comparisons among policy instances; it does not identify an architecture-only causal effect because the historical training sources were not re-standardized. The second retrains ACT students from a common simulation-expert pool under three demonstration-selection rules. All nine planned students have completed training and evaluation under both A0 and A2. We report allocation effects separately by execution mode and compare modes within each fixed selected checkpoint.

The completed work comprises (i) spatial evaluation with explicit perturbations, exclusions, and paired initial states; (ii) new-seed confirmation of a localized scan finding; (iii) automated demonstration generation with physical execution and replay quality gates; and (iv) a same-budget comparison of three spatial-coverage selections across three completed training seeds under both execution modes. We introduce no neural architecture and do not present the workflow itself as a newly validated algorithm.

![Study design](figures/fig1_design.svg)

*Figure 1. Study design. Boxes represent the experimental and data flow rather than results or photographs of the physical environment. Frozen-policy comparisons and student data comparisons are separate evidence layers; only completed components are included.*

## 2 Related Work and Study Positioning

ACT combines a Transformer with action chunking for robot manipulation sequence generation [1]. Diffusion Policy models action sequences as a vision-conditioned denoising diffusion process and uses receding-horizon control [2]. These methods provide the policy baselines here, but their names do not imply robustness to spatial translation. Results from other robots or standard pushing benchmarks are not substituted for measurements in the present environment.

Distribution shift between training and deployment is a classical imitation-learning problem. DAgger obtains expert labels on states induced by the learner and aggregates the resulting data [3]. The simulation expert in this study independently generates offline trajectories; it does not iteratively label states visited by the students. The present procedure is therefore not DAgger and does not claim to remove closed-loop error accumulation.

Spatial generalization has also been studied directly. Hand-eye Action Networks use a goal-related action-space representation to investigate generalization to new scene configurations [4]. Work on compositional generalization and robotic data collection shows that coverage of environmental factors and their combinations is a variable that merits separate control [5]. Our study introduces no spatially invariant representation. Instead, within a fixed robotic task, frozen policy instances, and a restricted expert candidate pool, we distinguish spatially conditional behavior from the empirical association between demonstration selection and student behavior.

ACT and Diffusion Policy are thus implementation foundations for this study, while the measured question concerns the behavior of specific policy instances under controlled position changes. Automated demonstrations construct a training pool; they are not online expert corrections on student-induced states. Data coverage, coordinate representation, visual representation, and policy structure may all affect spatial generalization. The current experiment directly manipulates only selection from a finite candidate pool.

The task uses a robotic arm, two cameras, and MuJoCo contact dynamics. Even when the task is called PushT, its success rates should not be compared numerically with other two-dimensional pushing benchmarks. The findings are positioned as an empirical evaluation and data study in a particular robotic simulation. Claims of novelty require the verified related-work record and complete replications; this manuscript does not claim to solve spatial generalization for the field.

## 3 Experimental Setting and Methods

### 3.1 Task, observations, and actions

We use the MuJoCo physics engine [6]. A robotic arm pushes a planar T-shaped object until its position and orientation match a target. The control interval is 0.1 s, and each neural-policy episode runs for at most 1000 control steps. Observations contain two 224×224 RGB images and a five-dimensional joint state. Actions are two-dimensional absolute planar control targets. The expert can read object and target ground truth; student inputs contain no privileged object or target state.

Let the planar object-center position be bₜ and the target position be g, with planar orientations θₜ and θg. A single-step success indicator is

**Sₜ = 1{‖bₜ − g‖₂ ≤ 0.015 m and |wrap(θₜ − θg)| ≤ 5°}.** (1)

A neural-policy episode ends at the first satisfaction of (1) or at the termination condition. An episode whose reset state already satisfies (1) remains in the raw record but is excluded from the valid-success denominator. Policy success uses first attainment and does not require an additional hold period. The expert quality gate is different: it requires the pose to remain within tolerance for 10 control steps. This distinction is retained when interpreting expert and student results.

![Recorded expert demonstration](figures/fig5_recorded_expert.svg)

*Figure 2. Recorded expert observations. The upper and lower rows are the original two-camera views; columns show initial, intermediate, and final frames. The deterministic selection rule is the smallest seed in the home training set (42000), with frames 0, 22, and 44. This figure illustrates the task and observations; it is not used to estimate aggregate expert success. No generated image replaces the experimental frames. The original NPZ path and SHA256 are recorded in evidence/expert_figure_source.json.*

### 3.2 Spatial perturbations

Starting from a reference reset, we define a translation vector δ. An object perturbation moves only the object, b₀′=b₀+δ. A goal perturbation moves only the goal, g′=g+δ. A joint perturbation moves both. Joint translation preserves the object-to-goal translation relationship, but leaves the robot and cameras fixed; it is therefore not a strict symmetry transformation of the full system and cannot by itself test translation equivariance causally.

The exploratory scan measures −40, −20, −10, +10, +20, and +40 mm along each of the x and y axes. The three perturbation types yield 36 offset conditions; the reference position and one historical goal anchor make 38 conditions in total. Each condition and policy uses 20 initial-state seeds. Figure 3 displays only the 36 symmetric axial scan positions and does not interpolate unmeasured positions into a continuous performance region.

Student evaluation focuses on goal translation and includes 13 conditions: home and ±10, ±20, and ±30 mm along both axes. The ±20 mm positions are candidate training positions. The ±10 mm positions are called interpolation tests relative to this design, and ±30 mm positions are called extrapolation tests. “Interpolation” describes geometric location only; it does not establish that the policy input distribution lies inside the training distribution. The home-only group receives no ±20 mm demonstrations, so these positions are also unseen during demonstration training for that group.

### 3.3 Frozen policies and execution configurations

Three ACT execution variants share one existing checkpoint with a prediction chunk length of 16. A0 executes six actions at a time without temporal ensembling. Step1 executes one action at a time without temporal ensembling. A2 replans at every step and uses temporal ensembling with coefficient 0.01. Diffusion uses an existing checkpoint with a frozen configuration of 100 diffusion timesteps and a DDPM scheduler. We do not compare fewer sampling steps, alternative schedulers, or a distilled diffusion policy.

| Configuration | Policy-weight source | Execution difference | Use in this study |
|---|---|---|---|
| ACT A0 | Existing ACT checkpoint | Six-step execution, no ensembling | Baseline, local confirmation, student evaluation |
| ACT Step1 | Same ACT checkpoint | One-step execution, no ensembling | Execution-mechanism comparison |
| ACT A2 | Same ACT checkpoint | Replanning each step, ensembling coefficient 0.01 | Scan, confirmation, student evaluation |
| Diffusion | Existing Diffusion checkpoint | Frozen DDPM configuration | Scan and confirmation |

*Table 1. Policy instances and execution configurations. Historical ACT and Diffusion training sources were not unified in this round, so cross-policy comparisons do not isolate architecture as the only changed factor.*

### 3.4 Separation of exploration and confirmation

The first round contains 240 baseline records, 1520 scan records, 520 execution-mechanism records, and 1400 first-round confirmation records. Repeated inference from a baseline checkpoint is not an independent training replication. First-round confirmation selected seven conditions; ACT A2 and Diffusion each used 100 paired initial states per condition. Selection favored points near a prespecified success-rate threshold and was not guaranteed to cover the largest policy disagreement.

After scanning, local confirmation selected home, goal x +20 mm, and joint x +20 mm. A0, A2, and Diffusion each used 100 paired initial states, for 900 records. Seeds began at 34000 and were separate from scan seeds. Before this round, three primary comparisons were frozen: A0 versus Diffusion and A2 versus Diffusion at goal x +20 mm, and A2 versus Diffusion at joint x +20 mm. “Planned” refers to a locally frozen execution plan; the study was not externally preregistered.

### 3.5 Automated simulation expert and demonstration quality

The expert constructs candidate contact and pushing primitives from the current simulation state, evaluates candidate actions in an independent simulation-state copy, and selects an action sequence using a position-and-orientation cost. The cost contains squared position error and weighted squared angular error. Each planning round starts from the state after actual execution. Except for reset initialization, object state evolves through physical integration and contact dynamics; success is not manufactured by writing the target state directly.

Each attempt is limited to 500 control steps, 25 pushing primitives, and 240 s, with at most 48 candidates. Each two-dimensional action change is at most 12 mm and is constrained by the action workspace. A trajectory enters the accepted list only if it is not initially successful, reaches the pose tolerance and holds it for 10 steps, has valid observation-action timing, obeys the action constraints, and passes replay. Replay requires a maximum qpos deviation of no more than 10⁻⁶. These gates establish compliance with the project’s simulation quality contract, not optimality or transfer to a physical robot.

The formal collection plan contains 248 attempts: 172 train, 38 validation, and 38 test. Both failed attempts and accepted records are retained. A further 60 paired expert diagnostics on local-confirmation initial states form a diagnostic set and are not automatically added to the student pool.

### 3.6 ACT students and same-budget coverage comparison

The student pool contains 40 accepted train demonstrations: 24 home demonstrations and four demonstrations at each of the four goal x/y ±20 mm positions. Each student uses 20 trajectories. Home-only selects 20 home trajectories; random selects 20 from the 40-trajectory pool; balanced selects four trajectories from each of five positions. Shared normalization statistics are computed from the 40 train trajectories only, excluding validation and test data. Images use common ImageNet normalization constants.

The controlled quantities are the number of demonstrations and the optimizer update budget, not exactly equal numbers of independent states, trajectory lengths, or environmental interactions. Shared statistics also give the home-only student calibration information from the full candidate pool; the condition should not be interpreted as complete isolation to 20 home trajectories. Each sample first selects a trajectory uniformly and then a time position uniformly within that trajectory, reducing the advantage of longer trajectories under frame-uniform sampling.

ACT parameters are reinitialized, and the visual backbone uses the common ImageNet initialization; students are not fine-tuned from the old ACT checkpoint. Adam uses learning rate 10⁻⁴, weight decay 10⁻⁶, and gradient clipping at 10. A 500-step warmup is followed by cosine scheduling. Training uses minibatches of 4, gradient accumulation of 4, effective batch size 16, fp32 arithmetic, and 5000 optimizer updates.

Formal student checkpoints are selected only by action L1 on independent validation trajectories at the five training positions. Four fixed time positions per validation trajectory are evaluated after masking padding, and trajectories receive equal weight. Checkpoints are saved every 1000 steps. This is a sparse offline action-prediction check; it is not rollout success and does not guarantee selection of the best closed-loop checkpoint.

The planned training seeds are 101, 202, and 303, with paired selection seeds 901, 902, and 903. All nine students completed all registered evaluations in both modes. The campaign ended at 2026-09-17 01:29:16 UTC without skipped matrix nodes and passed the offline full-suite verifier. Each student is evaluated with A0 and A2 over 13 conditions and 100 initial states per condition, for 2600 planned rollouts. All models use the same test seed set (80000–80099). Final tests are not used to select a checkpoint or inference mode.

### 3.7 Statistics and reproducibility audit

For each condition, valid success is reported as p̂=k/n with a pointwise Wilson 95% confidence interval [7]. Paired policy comparisons use common valid initial states. If b denotes successes by policy A only and c denotes successes by policy B only, a two-sided exact binomial McNemar test is applied to the b+c discordant pairs. Holm correction is applied to the three local primary comparisons [8]; exploratory and confirmation families are not combined.

The same initial-state seed is used at multiple positions, and multiple episodes come from one trained model; regional episodes are therefore not independent training replications. Student results are reported by trained model and condition, with run-level macro-averages, descriptive means, sample standard deviations, ranges, and matched-run contrasts. There are only three runs per group, and each run changes both optimizer and selection seeds. We do not infer a population-level coverage effect from pooled episode counts or assign a causal interpretation to between-run variation. Regional pooled counts and condition macro-averages differ: the former pool successes and valid episodes before division, whereas the latter give equal weight to each condition’s success rate.

The final audit checks all 23400 student episode JSON records against registered keys, job hashes, reset seeds, policy identities and conditions. All nine evaluation stages have PASS gates, each with 2600 observed records and 2568 valid outcomes. Both modes contain 11700 records and 11556 valid outcomes; initially successful exclusions total 288 across the study. A0 and A2 share exactly the same valid condition/reset pairs within every student. Training terminals and selected-checkpoint receipt identities were checked.

The existing full-suite verifier additionally returned PASS for the full campaign with no skipped matrix stages. Its verification log is retained. This confirms the implemented evidence contract, not an independent scientific replication, code-correctness proof, or fresh replay of all policy trajectories. The historical fixed-policy results retain their earlier documented audit provenance. The analysis did not change training, evaluation, stopping rules or recorded outcomes.


## 4 Results

### 4.1 Spatial response depends on perturbation object and direction

![Spatial scan](figures/fig2_spatial_scan.svg)

*Figure 3. Discrete spatial response in the exploratory scan. Cells show successes/valid episodes and color encodes the success proportion; 20 attempts were planned per cell. The figure includes 36 axial positions for object, goal, and joint translation. ACT A2 and Diffusion use the same conditions and seed set. Initially successful resets produce some denominators of 19. The figure does not represent a continuous region or provide simultaneous confidence coverage over the scan.*

At object x +40 mm, ACT A2 and Diffusion achieve 13/20 and 11/20, respectively; at goal x +40 mm, both achieve 0/20. At object y +40 mm, the corresponding counts are 17/20 and 13/20, whereas goal y +40 mm gives 0/19 and 7/19. These points show that treating “position change” as a single variable hides differences among perturbation objects.

At goal x +20 mm in the scan, A2 achieves 4/20 and Diffusion 15/20. There are 0 versus 11 discordant pairs, with exact p=0.0009766 and exploratory Holm-adjusted p=0.037109 across the 38 scan points. This finding localized the subsequent confirmation question; scan and confirmation samples must not be pooled and then treated as a prespecified independent test.

### 4.2 First-round confirmation did not detect a difference and does not establish equivalence

| First-round confirmation condition | ACT A2 | Diffusion |
|---|---:|---:|
| home | 84/100 | 80/100 |
| goal x −10 mm | 79/100 | 77/100 |
| goal y +10 mm | 76/100 | 80/100 |
| object x +20 mm | 73/100 | 66/100 |
| object y −10 mm | 76/100 | 71/100 |
| joint x −10 mm | 78/100 | 81/100 |
| joint y −10 mm | 75/100 | 76/100 |

*Table 2. Seven-condition first-round confirmation. This round and the next section use different seeds and condition sets; the difference between the two home point estimates must not be interpreted as a policy change. The previously recomputed Holm-adjusted values for all seven paired comparisons are 1.0. This is failure to reject a zero difference, not an equivalence result.*

The first-round selection did not include goal x +20 mm. Thus, the first round’s lack of detected differences and the later local difference can coexist because they address different spatial conditions. Averaging the selected seven points cannot represent the full goal workspace or rule out policy-ordering differences in unmeasured areas.

### 4.3 New-seed confirmation identifies local policy differences

![Local independent confirmation](figures/fig3_local_confirmation.svg)

*Figure 4. Success rates in local independent confirmation. Each point has n=100; error bars are pointwise Wilson 95% intervals rather than a simultaneous interval for the three comparisons. Exact primary-test results are given in Table 4.*

| Condition | ACT A0 | ACT A2 | Diffusion |
|---|---:|---:|---:|
| home | 79/100 | 74/100 | 83/100 |
| goal x +20 mm | 22/100 | 29/100 | 70/100 |
| joint x +20 mm | 13/100 | 35/100 | 63/100 |

*Table 3. New-seed local confirmation. All 900 records are valid.*

At goal x +20 mm, the Diffusion point estimate exceeds A0 and A2 by 48 and 41 percentage points, respectively. At joint x +20 mm, it exceeds A2 by 28 percentage points. For the goal condition, the approximate Wilson 95% intervals are [15.0%, 31.1%] for A0, [21.0%, 38.5%] for A2, and [60.4%, 78.1%] for Diffusion. Paired analysis additionally accounts for common successes and failures on the same initial states.

| Condition and comparison (A versus B) | A only | B only | Exact p | Holm-adjusted p |
|---|---:|---:|---:|---:|
| goal x +20 mm: A0 versus Diffusion | 4 | 52 | 1.1008×10⁻¹¹ | 3.3024×10⁻¹¹ |
| goal x +20 mm: A2 versus Diffusion | 8 | 49 | 2.7169×10⁻⁸ | 5.4337×10⁻⁸ |
| joint x +20 mm: A2 versus Diffusion | 15 | 43 | 3.0695×10⁻⁴ | 3.0695×10⁻⁴ |

*Table 4. Three local primary paired comparisons. p values were recomputed by the manuscript build script. Conclusions are limited to the current checkpoints, execution configurations, conditions, and initial-state generation.*

These results support spatially conditional local differences rather than a claim that ACT is uniformly more accurate than Diffusion. The local Diffusion advantage likewise cannot be extended to all positions or all diffusion implementations. Home was not a primary comparison in this round; its point estimate alone cannot establish a difference at the reference position.

### 4.4 Execution cost and task success are distinct dimensions

| Condition | A0 mean wall time (s) | A2 mean wall time (s) | Diffusion mean wall time (s) |
|---|---:|---:|---:|
| home | 2.60 | 7.49 | 100.93 |
| goal x +20 mm | 6.44 | 18.11 | 166.64 |
| joint x +20 mm | 6.83 | 17.67 | 200.23 |

*Table 5. Mean episode wall-clock time in new-seed local confirmation, including successful and failed episodes. Values are wall_s from valid records, not isolated neural-network inference latency.*

Recorded ACT episode times are lower than those of the present Diffusion configuration. Wall time is affected by episode length, failure timeouts, rendering, environment computation, execution mode, and machine load. A shorter episode can therefore reflect earlier termination as well as lower computation. We do not convert these values into a physical-robot speed-up factor and did not perform an independent statistical test of timing. Success and computational cost are reported separately.

### 4.5 Automated expert demonstrations pass quality gates; passing quality gates does not imply student learning

| Split | Planned attempts | Accepted demonstrations |
|---|---:|---:|
| train | 172 | 168 |
| validation | 38 | 38 |
| test | 38 | 37 |
| Total | 248 | 243 |

*Table 6. Formal expert collection. All five rejected attempts are retained; the acceptance rate is 98.0% (243/248, rounded). Subsequent students use only the predefined 40-trajectory train candidate pool and its corresponding validation data, not all accepted demonstrations.*

Local paired expert diagnostics accept 57/60 records. Because the expert uses privileged state and online simulation lookahead, this value is neither an upper-bound estimate for the visual students nor evidence that every failed policy reset is solvable. Feasibility requires seed-matched analysis rather than comparison of aggregate proportions alone.

In a development pilot, 16 home demonstrations were used for 1000 training steps. On the same 20 new initial states, the initial student achieved 0/20 and the trained student 4/20, satisfying the project’s prespecified engineering learning-signal gate. This demonstrates an observable task-learning signal, but it is not validation of high success or spatial generalization and does not replace the formal three-group comparison.

### 4.6 Complete demonstration-coverage comparison

![Illustrative training curves](figures/fig6_training_curves.svg)

*Figure 5. Actual seed-101 training objectives, retained only as an illustrative training-log panel. All nine students completed 5000 updates. Loss curves alone do not rank closed-loop success.*

![All models and modes](figures/all_modes_regions.svg)

*Figure 6. Complete A0 and A2 results. Each dot is a trained model's regional condition-macro success; within-group horizontal offsets identify seeds 101, 202 and 303. Horizontal bars are means, not confidence intervals. The standard deviations in Table 7 describe observed variation across three runs.*

| Mode | Data allocation | Home | ±10 mm | ±20 mm | ±30 mm |
|---|---|---:|---:|---:|---:|
| A0 | Home-only | 33.33 ± 1.56 | 28.89 ± 1.85 | 19.35 ± 3.02 | 7.94 ± 2.27 |
| A0 | Random | 28.91 ± 7.24 | 23.60 ± 5.45 | 19.69 ± 7.09 | 10.96 ± 5.66 |
| A0 | Balanced | 26.19 ± 12.68 | 21.54 ± 9.19 | 15.67 ± 7.63 | 10.71 ± 4.42 |
| A2 | Home-only | 23.81 ± 4.12 | 20.77 ± 6.72 | 14.41 ± 4.00 | 6.70 ± 1.46 |
| A2 | Random | 22.79 ± 3.28 | 17.78 ± 2.74 | 13.83 ± 2.19 | 8.78 ± 1.15 |
| A2 | Balanced | 16.67 ± 7.17 | 15.21 ± 7.18 | 12.65 ± 5.92 | 8.61 ± 2.69 |

*Table 7. Condition-macro success percentages, reported as mean ± sample standard deviation across three training runs. These are not confidence intervals and do not treat rollout episodes as independent trained models.*

Under both execution modes, home-only has the highest descriptive mean at home and ±10 mm. Random has the highest mean at ±30 mm in both modes. At ±20 mm, random is highest under A0, whereas home-only is highest under A2. At ±30 mm, random and balanced are particularly close: 10.96% versus 10.71% for A0 and 8.78% versus 8.61% for A2. These small point-estimate differences do not establish superiority or equivalence.

| Mode | Training seed | Home-only | Random | Balanced | Balanced − random (pp) | Balanced − home-only (pp) |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 101 | 33/398 | 36/398 | 63/398 | +6.79 | +7.54 |
| A0 | 202 | 22/398 | 69/398 | 33/398 | -9.04 | +2.78 |
| A0 | 303 | 40/398 | 26/398 | 32/398 | +1.50 | -2.01 |
| A2 | 101 | 31/398 | 36/398 | 39/398 | +0.75 | +1.99 |
| A2 | 202 | 20/398 | 39/398 | 22/398 | -4.26 | +0.51 |
| A2 | 303 | 29/398 | 30/398 | 42/398 | +2.99 | +3.26 |

*Table 8. Extrapolation counts and matched-run contrasts in both modes. Counts pool four ±30 mm locations; differences use equal-condition macro rates. Run labels pair optimizer and selection seed settings, rather than independently sampled demonstration cohorts.*

![Coverage contrasts](figures/all_modes_contrasts.svg)

*Figure 7. Balanced-minus-baseline effects by run and region. Both modes are shown. Connecting lines organize categorical regional summaries and do not interpolate a spatial performance surface.*

Balanced-minus-random extrapolation effects change sign across runs in both A0 and A2. Balanced-minus-home-only changes sign in A0; in A2 its extrapolation point differences are positive for all three runs, but reference-location effects are mixed and the replication is limited to three runs. This narrower descriptive pattern should be retained without promoting it to a general coverage guarantee.

All nine selected checkpoints precede the final training step: five at step 3000, two at 4000, and two at 2000. Balanced/202 and balanced/303 selected step 2000. Earlier selection is not inherently an error; the evidence motivates a selected-versus-final diagnostic rather than establishing model-selection failure.

### 4.7 Execution mode changes the observed outcome

| Data allocation | Training seed | A0 successes | A2 successes | Valid per mode | A0 − A2 macro (pp) |
|---|---:|---:|---:|---:|---:|
| Home-only | 101 | 239 | 207 | 1284 | +2.52 |
| Home-only | 202 | 239 | 132 | 1284 | +8.37 |
| Home-only | 303 | 284 | 226 | 1284 | +4.51 |
| Random | 101 | 202 | 162 | 1284 | +3.14 |
| Random | 202 | 330 | 187 | 1284 | +11.16 |
| Random | 303 | 195 | 196 | 1284 | -0.09 |
| Balanced | 101 | 323 | 222 | 1284 | +7.89 |
| Balanced | 202 | 176 | 88 | 1284 | +6.87 |
| Balanced | 303 | 145 | 171 | 1284 | -2.01 |

*Table 9. A0 and A2 applied to the same selected checkpoint. Pooled successes cover all 13 conditions. The difference column uses 13-condition macro averages; it is not calculated from a pool of independent trained-model observations.*

![Execution-mode effects](figures/execution_mode_effects.svg)

*Figure 8. A0 minus A2 condition-macro success for each of the nine students. Positive values favor A0. Seven models favor A0; random/303 and balanced/303 favor A2. No across-model significance is inferred from this plot.*

Across all student records, A0 has 2133/11556 valid successes and A2 has 1591/11556. These pooled totals are descriptive only: reset seeds and training data recur, and they do not supply 11556 independent training replications. The seven-to-two model ordering is also descriptive because the models share data and design structure.

A0 and A2 differ in both action execution cadence and temporal ensembling. Consequently, these comparisons identify sensitivity to the combined execution configuration; they do not isolate temporal ensembling as a causal factor. The effect is not uniform: balanced/303 improves under A2, while random/303 has nearly identical performance.

### 4.8 Completed scope and remaining scientific limitations

All registered matrix jobs are complete. There are no missing student outcomes and no skipped matrix stages. Operational completion establishes a finished empirical phase, not a solution to spatial generalization. Reference competence remains low in both modes, and optimizer variation, demonstration selection and checkpoint choice have not been disentangled.


## 5 Discussion

### 5.1 From overall policy ranking to spatially conditional conclusions

The most direct support from the present evidence is performance separation among frozen policy instances at measured positions. Seven first-round points showed no detected difference, whereas two later offset conditions showed clear paired differences. Confirmation-condition choice therefore determines the scope of the conclusion, and a single overall average can conceal local failure. For deployment, reference-position success cannot be assumed to extend across the workspace.

We do not construct a continuous reliability boundary from discrete points. If a reliability threshold is set at 0.8, a point estimate near or above 0.8 does not establish that the confidence lower bound exceeds that threshold. Boundary estimation requires denser sampling near the boundary, an explicit spatial model, and simultaneous uncertainty treatment.

### 5.2 Demonstration coverage must be separated from other factors

The complete two-mode study shows variable coverage effects rather than a stable balanced-group advantage. Differences in trajectory difficulty, length, contact mode, subset quality, and optimizer behavior remain possible contributors. The balanced rule uses all four candidates from each non-home spatial cell; subsequent selection seeds mainly change the home subset. This is not sufficient independent resampling of every spatial cell. Future analyses should report demonstration identities, lengths, and provenance, separating initialization variation from data-subset variation.

Shared-pool normalization and the common five-position validation set are part of the fairness contract for this comparison, and they also limit the interpretation that each student was trained on only 20 independent pieces of information. Changing these settings would constitute a new experiment rather than a post hoc correction to the completed result.

### 5.3 The gap between expert and student

The expert uses simulation truth, candidate lookahead, and replanning; students predict actions from images and joint state. Passing physical replay gates does not show that a finite set of trajectories is sufficient for visual learning. If home performance is also low, action timing, closed-loop error accumulation, supervision windows, validation selection, and insufficient coverage should be diagnosed before attributing every failure to spatial extrapolation. These factors have not been isolated by intervention here.

### 5.4 Limitations

The study is limited to one robotic simulation task, a specified reset distribution, two existing checkpoints, and a finite set of execution configurations. Historical training data, optimization budgets, and initialization were not unified between the old models, so an architecture-only effect cannot be identified. Both modes are complete for three runs per allocation, but no Diffusion student was trained on the same expert data. Optimizer and data-selection randomness change together, preventing their separate attribution. Validation trajectories are few and use only sparse offline time points, which may be inadequate for closed-loop evaluation.

Spatial conditions are sampled discretely along two axes and do not cover arbitrary two-dimensional positions, rotations, visual appearance, or dynamics perturbations. Joint translation leaves the robot and cameras fixed and is not a complete geometric-equivariance test. Policy success uses first attainment, whereas expert quality requires stable holding. Excluding initially successful resets makes the statistical target the non-initial-success reset distribution rather than unconditional success over all resets. Wall-clock time is not a controlled hardware-load measure. No new physical-robot experiment was conducted, and transfer from simulation to a real robot is not established.

## 6 Conclusion

The completed study supports spatially conditional differences between the historical checkpoints and variable effects of fixed-budget demonstration allocation. Balanced allocation does not consistently outperform random selection across the available training runs; their mean extrapolation rates are close under both A0 and A2. A0 also yields higher overall condition-macro success for seven of the nine students, demonstrating execution-configuration sensitivity rather than a universal benefit from A2.

The current phase can close as an empirical study of spatial behavior, automated demonstration generation, and replicated ACT coverage baselines. It cannot close with a claim that spatial generalization has been solved. The next justified step is a bounded audit of learning contracts and checkpoint selection, followed only if warranted by independently generated data cohorts or a matched cross-model study. No additional large experiment is required merely to make the existing phase operationally complete.

## Data, Code, and Declarations

**Data and code availability.** The manuscript directory provides numerical tables, figure-building scripts, and input-hash manifests. Complete run records and checkpoints remain in the local project and have not yet been placed in a public archive. The authors must confirm the releasable scope and provide a persistent link before submission. Source code and data were not modified for manuscript preparation.

**Computational reproducibility.** The project’s existing LeRobot, PyTorch, and MuJoCo environment was used; manuscript analysis ran on CPU. Exact software versions, model configurations, and hardware identifiers must be verified with the final reproducibility package and must not be inferred from the analysis environment as a record of every historical experiment.

**Author contributions, funding, and conflicts of interest.** To be completed factually by the authors. No funding or conflict statement is assumed.

**AI assistance.** AI assistance was used to organize the draft and to write numerical-audit and plotting code. Images are simulation recordings or deterministic data plots. The authors remain responsible for verifying facts, citations, and conclusions and for following the target journal’s disclosure requirements.

## References

[1] Zhao T Z, Kumar V, Levine S, Finn C. Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware. arXiv:2304.13705, 2023. [Original paper](https://arxiv.org/abs/2304.13705).

[2] Chi C, Xu Z, Feng S, Cousineau E, Du Y, Burchfiel B, Tedrake R, Song S. Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. arXiv:2303.04137, 2023. [Original paper](https://arxiv.org/abs/2303.04137).

[3] Ross S, Gordon G, Bagnell D. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. Proceedings of AISTATS, PMLR 15:627–635, 2011. [Publisher version](https://proceedings.mlr.press/v15/ross11a.html).

[4] Wang C, Wang R, Mandlekar A, Fei-Fei L, Savarese S, Xu D. Generalization Through Hand-Eye Coordination: An Action Space for Learning Spatially-Invariant Visuomotor Control. arXiv:2103.00375, 2021. [Original paper](https://arxiv.org/abs/2103.00375).

[5] Gao J, Xie A, Xiao T, Finn C, Sadigh D. Efficient Data Collection for Robotic Manipulation via Compositional Generalization. Robotics: Science and Systems, 2024. [Conference version](https://www.roboticsproceedings.org/rss20/p013.pdf); [Author project and bibliographic information](https://iliad.stanford.edu/robot-data-comp/).

[6] Todorov E, Erez T, Tassa Y. MuJoCo: A physics engine for model-based control. IEEE/RSJ International Conference on Intelligent Robots and Systems, 2012:5026–5033. DOI: 10.1109/IROS.2012.6386109. [Author version](https://homes.cs.washington.edu/~todorov/papers/TodorovIROS12.pdf).

[7] Wilson E B. Probable Inference, the Law of Succession, and Statistical Inference. Journal of the American Statistical Association, 1927, 22(158):209–212. DOI: 10.1080/01621459.1927.10502953. [Scanned original](https://jhanley.biostat.mcgill.ca/c607/ch08/wilson_jasa_1927.pdf).

[8] Holm S. A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics, 1979, 6:65–70. [Scanned original](https://www.ime.usp.br/~abe/lista/pdf4R8xPVzCnX.pdf).

The ACT, Diffusion, and HAN records were checked against official arXiv metadata and abstracts; DAgger against the publisher page; Gao et al. against the authors’ official project page and BibTeX; and MuJoCo, Wilson, and Holm against original first-page records and bibliographic metadata. The spatial-regularization workshop candidate whose year could not be fully verified is not cited here.

## Appendix A. Final Evidence Scope

| Evidence block | Records | Status and use |
|---|---:|---|
| Historical baseline, scan, mechanism and first confirmation | 3680 | Previously audited historical evidence |
| Local historical-policy confirmation | 900 | Completed paired confirmation |
| Nine students, A0 | 11700 | Complete; 11556 valid |
| Nine students, A2 | 11700 | Complete; 11556 valid |
| Student study total | 23400 | Complete; 23112 valid; all nine evaluation gates PASS |

*Table 10. Final inclusion counts. The student campaign ended at 2026-09-17 01:29:16 UTC and the full-suite verifier returned PASS. Counts are not independent training replications. Pilot episodes and expert trajectories are not included in this table's student total.*

## Appendix B. Reproducibility Index

- figures/: eight manuscript figures in SVG/PDF/PNG formats; historical assets retained.
- tables/all_modes_summary.csv: regional results in both modes.
- tables/all_modes_coverage_contrasts.csv: matched-run allocation effects.
- tables/paired_execution_modes.csv: within-checkpoint mode comparisons.
- tables/regional_counts.csv: per-run counts and regional rates.
- tables/stage_status.csv and tables/training_selection.csv: completion and selection evidence.
- tables/frozen_records.csv: exact included episode identities.
- evidence/snapshot.json, evidence/complete_analysis.json and evidence/input_sha256.json: final scope, recomputation and provenance.
- evidence/suite_verification.log: full-suite verification result.
- evidence/legacy_snapshot_20260913.json: historical audit scope.
- Executable analysis sources: ../../reports/final_review_20260917/analyze_snapshot.py and complete_analysis.py. They use their own directory for outputs and must not be moved and executed without reviewing paths.

This completed edition replaces the interpretive scope of earlier partial snapshots without overwriting those artifacts or changing the experiment.

