# What fixed visuomotor policies reach under six-action execution and per-step replanning

Anonymous author working manuscript, revised 18 November 2026.

## Abstract

Which recorded outcomes accompany completion lost under frequent replanning: geometric tolerances never attained, or tolerances attained at different times? We investigate this question by reconstructing position, orientation and joint-completion events from archived manipulation trajectories. The primary comparison holds two learned action heads fixed across six-action execution, first-action replanning and temporal aggregation, using two 40-state pools. In three of four head–pool cells, first-action replanning reduces success by 37.5 percentage points while increasing failures that miss at least one tolerance by 40–45 points. Failures attaining both tolerances separately actually become less frequent. Of 51 six-action successes lost under first-action replanning, 35 attain neither tolerance; the fourth cell is at floor under all interfaces. Additional raw-trajectory strata show that initial tolerance satisfaction can substantially alter the apparent prevalence of asynchronous attainment. Our analysis separates missing component attainment from non-simultaneous attainment without interpreting either as a unique causal mechanism. The resulting evidence supports initial-state-aware, paired failure auditing rather than a new controller, a universal advantage of chunk execution, or a generalization claim.

## Introduction

Action-chunking policies predict several future controls from one observation. Executing a longer queue reduces the frequency of feedback, whereas repeatedly executing only the first prediction permits more frequent replanning. These interfaces can produce different task outcomes even when the learned parameters are unchanged. Recent research studies phase-aware horizons, observation context and the mechanisms behind chunking [6, 8, 4]. A complementary question concerns what the resulting trajectories actually fail to accomplish.

For manipulation with a joint position–orientation criterion, three statements differ: the object reaches the positional tolerance, it reaches the angular tolerance, and it reaches both at the same recorded instant. Separate eventual attainment does not imply joint completion. However, counting only episodes that attain both tolerances separately can create a misleading diagnostic: an interface that rarely approaches either tolerance may exhibit fewer asynchronous failures while performing substantially worse. Initial states already satisfying a component tolerance introduce another ambiguity if eventual attainment is described as learned progress.

We examine these ambiguities through a new retrospective analysis of raw simulated pushing trajectories. The primary evidence is a controlled serving-interface comparison of two fixed deterministic heads on two pools of physical initial states. Additional strata vary initial geometry, training recipe or policy instance, and are used to assess scope rather than pooled into one treatment effect. The original runs were collected for distinct evaluation objectives rather than prospectively designed for this event-level analysis.

The encoder-reuse companion supplement (section S5) previously reported all twelve primary success counts. Here we use the same episodes to identify the components reached on each member of a pair. The empirical contribution is threefold. First, we reconstruct a complete, mutually exclusive account of component non-attainment, separate attainment and joint completion, preserving initial-state satisfaction and episode stopping. Second, paired interface contrasts show that the large first-action replanning deficit is associated mainly with lost component attainment, even as asynchronous failures decrease. Third, independent archive strata illustrate how initial-state conditioning and evaluation cohort change the observed failure composition. The temporal-logic distinction is established; the contribution is the specific trajectory evidence and its implications for interpreting controller failures, not a new temporal metric or policy-learning algorithm.

## Related Work

Diffusion Policy generates action sequences through conditional iterative denoising [1]; ACT combines chunk prediction with a transformer policy and temporal aggregation [9]. Neither implies that a fixed execution horizon is universally optimal. PACE selects horizons using phase information [6]. Studies of open-loop execution and action chunking consider observation context, non-Markovian structure, error accumulation and implicit ensembling [8, 4]. Our comparisons isolate recorded outcomes of fixed serving interfaces, not these competing internal mechanisms. We do not evaluate the newer adaptive-horizon methods or compare their published scores with our simulator.

Learning and evaluation choices can materially change manipulation outcomes [5]. Critical Interval MSE examines task-critical action intervals for offline validation [3], while ProTracer develops proprioception-guided failure diagnosis [2]. Our audit instead uses deterministic geometric predicates on observed object states. It performs neither checkpoint selection nor learned semantic failure detection. Eventually satisfying a conjunction differs from satisfying its components eventually, as formalized in temporal-logic monitoring and control [7]. We use that distinction as bookkeeping, without claiming a new logical construction or a counterfactual controllability guarantee.

## Analysis Protocol

### Task predicates and exhaustive outcomes

The task is a custom MuJoCo SO100 planar pushing simulation, not the standard overlap-based PushT benchmark. Policies consume RGB observations and joint measurements; evaluation object/goal pose is not a policy input. Controls are absolute planar mocap targets. Each episode has at most 1,000 controls. Let d_t denote planar object–goal distance and e_t absolute wrapped yaw error at saved state t. The original success predicates are

pₜ = 1[dₜ ≤ 0.015 m],  yₜ = 1[eₜ ≤ 5°]  (1)

We retain the original thresholds rather than choose them to obtain an effect. Define

P = maxₜ pₜ,  Y = maxₜ yₜ,  J = maxₜ(pₜyₜ),  B = PY  (2)

Five mutually exclusive outcomes follow: neither component attained; position only; yaw only; both attained but never jointly (B=1,J=0); and joint completion (J=1). If U=1-B is missing-component attainment and D=B-J is asynchronous attainment, then

1 − J = U + D, where U = 1 − B and D = B − J  (3)

This is an exact observed-outcome partition. B is not an estimate that a modified controller could succeed, and D is not a causal diagnosis. In particular, a change in D alone cannot rank task competence: U may change in the opposite direction.

We separately record p_0, y_0, first hits and all false-to-true threshold entries after initialization. The stratum p_0=y_0=0 distinguishes initially unmet tolerances from eventual attainment inherited at reset. Filtering this stratum changes the population; it is reported alongside, rather than substituted silently for, the original eligible cohort. Conditional quantities such as Pr(J=1| B=1) likewise select trajectory-dependent populations and are descriptive, not mediation effects.

### Reconstruction, pairing and uncertainty

For every included trajectory we reopen its original NPZ and episode receipt, verify the recorded file hash, and recompute distance from object/target coordinates where present. We check absolute angular error against saved signed error and reconstruct wrapping where raw object/target yaw pairs are available. We compare the reconstructed first joint hit with the original success flag. Initial success exclusions remain excluded; unsuccessful valid episodes are retained. The audit records source bytes, missing fields, original endpoints and observation length. It adds no training, neural inference, simulator execution or synthetic trajectory reconstruction.

Primary comparisons pair physical initial states within each fixed head and pool. We report each of the four head–pool cells, including the all-zero cell. Pointwise 95% paired-bootstrap intervals use 10,000 draws of the 40 roots with replacement and RNG seed 20261031. The same draw resamples both arms of a contrast. These retrospective intervals condition on the fixed models and sampled pool; they are neither simultaneous confidence statements nor estimates over retraining seeds. No significance search, outcome-based sample replacement or pooled independent-row test is performed. A degenerate empirical interval in an all-zero cell is not evidence of population equivalence.

## Archive and Controlled Comparisons

### Primary serving-interface study

Two deterministic six-target action heads, A and B, retain the same frozen visual conditioning within each comparison. Their outputs are deployed in three modes: H6 predicts and executes a six-action queue; H1 requeries at every control and executes the first lane; TE also requeries at every control but aggregates overlapping predictions. Thus H1/TE change query exposure and the observation stream as part of their serving interface. They are not equal-compute interventions or new training runs.

Both heads are fixed 3,000-update endpoints (optimizer seeds 6101/6102), trained on the same cached split of 24 demonstrations and four diagnostic trajectories. Each MLP maps 266 features through two 256-wide LayerNorm/GELU layers to 12 outputs, reshaped as six absolute XY targets. Their common data source does not supply independent training-data replication. At query time t, every mode receives adjacent observations [o_t-1,o_t], with [o_0,o_0] at reset; H6 therefore observes [o_5,o_6] at its next query, not [o_0,o_6]. H1 uses lane zero of each new chunk. Writing C_s[k] for the physical target at lane k predicted at control s, TE executes

aₜ = sumₛ exp[−0.01(t−s)] Cₛ[t−s] / sumₛ exp[−0.01(t−s)],  s = max(0,t−5), …, t  (4)

The current chunk is added before execution, so startup uses one through six aligned predictions. This aggregates predictions for the same absolute control instant, rather than smoothing previously executed commands. All 480 primary records start outside both component tolerances. Across 80 roots and 160 head–root pairs, the first joint hit ended 129 trajectories before the horizon. The remaining 351 reached control 1,000 without a joint hit. A separate pass through all 480 original trajectory files and their receipts reproduced every primary first-hit index, stopping count and paired outcome. The largest difference between coordinate-derived and saved planar distance was below 3 × 10⁻¹⁷ m. The primary archives retain signed yaw error but neither absolute yaw angle, so the angular check uses the saved signed error. Every record contains one initial state and one saved state per control. Sustained performance after a first success is unobserved.

Pool A contains 40 development roots per head, crossed with all three modes: 240 trajectories. Pool B contains a further 40 roots per head and mode: another 240. The two pools have disjoint root identifiers; this is a separate pool, not independent retraining or a prospectively held-out test of the new audit. Original physical-state hashes and saved object/target/effector coordinates, joints and angular fields match within each paired arm. Current head-file SHA-256 identities match the original frozen input pins in Pool A and endpoint pins in Pool B; bridge and action-normalization identities also match. A complete historical in-memory encoder dump is unavailable, so identity verification is limited to those recorded components and raw input/state evidence.

### Scope strata and initial-state controls

Table I accounts for all included records. A retained home-state stratum provides 1,000 trajectories from ten fixed policy instances, including compact regressors, diffusion, ACT and hold; all 100 shared initial states start outside both tolerances. These policies differ in training and input interfaces and are not used to infer a cadence-only effect. A separate diffusion-recipe stratum contains four seed pairs trained to fixed 1,000/4,000-update endpoints: 1,200 attempts, with the same two initial-success resets excluded in each of eight cells. Duration and cosine-schedule denominator co-vary, precluding an isolated duration interpretation.

The spatial scan crosses two historical policy instances with 38 perturbation conditions and 20 roots. Four initially successful records remain excluded. A separate 20-episode teacher screen crosses four opened roots with home and four 30 mm target shifts. Its roots overlap the retained identifier set, so it is not untouched confirmation. The scan uses 10/20/40 mm regular offsets and a separate asymmetric probe; it is not the same 30 mm design. Neither conditions, optimizer seeds nor repeated roots are counted as independent replications. A later learning-intervention archive with changed weights is excluded from the primary interface analysis.

Table I. Included archive strata. Counts are model–condition–root outcomes, not independent physical states. Each stratum retains its own estimand and exclusions.

| Stratum | Attempted | Valid |
| --- | --- | --- |
| Primary execution, Pool A | 240 | 240 |
| Primary execution, Pool B | 240 | 240 |
| Retained home-state policies | 1000 | 1000 |
| Separate diffusion recipes | 1200 | 1184 |
| Exploratory spatial scan | 1520 | 1516 |
| Teacher perturbation screen | 20 | 20 |
| Total records, descriptive only | 4220 | 4200 |

## Results

### More frequent queries lose component attainment

Figure 1 reports every primary cell. H6/H1/TE joint-success counts are 18/3/18 for head A and 21/6/21 for head B in Pool A; Pool B counts are 20/5/17 and 0/0/0. The last cell reaches neither component under any mode and remains part of the result.

In each of the three non-floor cells, H1 minus H6 success is -37.5 percentage points (pp). Pointwise paired intervals are [-55,-20] for both Pool A heads and [-57.5,-17.5] for Pool B/head A. Missing-component failures increase by 40, 40 and 45 pp, with intervals [22.5,57.5], [20,57.5] and [27.5,62.5]. Both position-ever and yaw-ever attainment decrease. Meanwhile asynchronous failures decrease by 2.5, 2.5 and 7.5 pp; their counts change 2→1, 1→0 and 4→1. The asynchronous differences have pointwise intervals including zero. Their direction nevertheless illustrates why fewer such failures is not itself improved control: it accompanies much greater non-attainment and lower success.

![Attainment counts in all twelve head, pool and interface cells](attainment.png)

**Figure 1.** Each row contains 40 head–root outcomes. Position and yaw count as joint success only when they satisfy their tolerances at the same saved state.

Pairwise transitions sharpen that interpretation. H1 loses 16, 17 and 18 H6 successes while gaining 1, 2 and 3, respectively. Among the lost successes, neither tolerance is attained in 10/16, 12/17 and 13/18 cases (Fig. 2). Only 0, 0 and 1 losses attain both tolerances separately. The descriptive sum, 35 of 51 losses reaching neither component, is not a new independent sample or a causal mediation proportion. It does show that a yaw-only or synchronization-only description would miss most observed losses.

![Outcomes under per-step replanning for all 59 head–root pairs successful under six-action execution](paired_transitions.png)

**Figure 2.** Starting with the 59 H6 successes, H1 preserved eight, reached both tolerances separately in one, reached position alone in six, reached yaw alone in nine and reached neither in 35. The empty fourth row has zero H6 successes. Six other pairs acquired success under H1. Each pair contributes once to its head and pool.

### Temporal aggregation restores more than synchrony

TE minus H1 increases joint success by 37.5, 37.5 and 30 pp in the non-floor cells, with pointwise intervals [20,55], [20,55] and [12.5,47.5]. Missing-component failures decrease by 35, 42.5 and 30 pp. The aggregation benefit therefore includes increased component attainment, rather than merely coincident threshold timing after both components are already reached. The all-zero head remains all zero. Pool B/head A has TE 17/40 versus H6 20/40, so the developmental equality in Pool A does not establish general equivalence. Different prediction aggregation and query exposure also prevent interpreting these results as a pure feedback-frequency mechanism.

### Initialization changes the apparent failure composition

The separate diffusion recipes expose a concrete initialization issue. Among each recipe's 592 valid records, 40 begin inside the position tolerance and 64 inside the yaw tolerance, leaving 488 records with both initially unmet. For the short recipe, asynchronous failures number 64/573 failures overall but 22/479 in the initially-unmet stratum: 11.2% versus 4.6%. Thus 42 of the 64 asynchronous records begin with one tolerance already met. The longer recipe gives 87/513 versus 57/442 (17.0% versus 12.9%); 30 asynchronous records have initial component satisfaction.


This conditioning is not an improved success definition or proof that initially satisfied tolerances are irrelevant. It distinguishes acquiring both tolerances during execution from losing and regaining a tolerance initially supplied by the environment. The original eligible cohort and all exclusions are preserved. Within the initially-unmet stratum, missing-component failures still dominate: 457/479 for the short recipe and 385/442 for the longer recipe. The change across recipes remains confounded with the learning-rate schedule.

### Failure composition depends on the evaluation stratum

The retained home-state policies start outside both tolerances. Asynchronous attainment accounts for 2/50 and 3/59 failures in the two compact heads, 8/66 and 3/67 in native ACT, and 4/29 in the diffusion teacher. These fixed-instance observations do not support a general claim that missing temporal coordination dominates their failures.

The 20-episode teacher screen instead has yaw attainment in all 20 episodes, position attainment in 12, and joint completion in six. Its 14 failures divide into eight yaw-only and six asynchronous cases. All four roots begin outside both tolerances. This is a genuine conjunction failure subgroup, not initialization satisfaction; its 6/14 share is descriptive for four opened roots and cannot be generalized as a teacher-population rate. In the spatial scan, excluding episodes initially inside either tolerance leaves 683 records per historical model; asynchronous cases remain 63 and 65. Initial-state auditing therefore changes some interpretations without explaining away every separate-attainment case.

## Interpretation, Limits and Next Test

An exploratory sensitivity grid uses every combination of 10/15/20 mm and 3/5/7 degrees on the saved primary trajectories. In all nine cells, H1 increases missing-component attainment failures in each non-floor head–pool comparison: ranges are +7.5–40, +7.5–52.5 and +17.5–45 pp. The direction also persists when both tolerances are initially unmet. The fourth head–pool cell remains at floor. These are prefix-observation sensitivities, not new policy evaluations: a trajectory stopped at original success can be censored under a stricter criterion. The original thresholds remain primary, and no grid cell is selected to redefine task success.

The primary evidence identifies an effect of the tested serving interfaces on recorded outcomes, conditional on fixed endpoints and paired initial states. It does not identify whether observation context, action smoothness, unmodeled contact, non-Markovian demonstrations or implicit ensembling explains that effect. More queries, changed observation histories and changed commands occur together. Component events localize what is absent from a trace; they do not establish physical impossibility, a learned internal skill or a unique repair.

The audit is retrospective and exploratory. Its temporal predicates and thresholds inherit the original task, but its decomposition and intervals were not publicly preregistered before the archived outcomes existed. The two heads share training resources; the two pools are not independent training replications. The secondary strata differ in data, policy, perturbation and stopping history. We therefore report cell-level estimates and do not turn 4,200 valid records into 4,200 independent initial conditions or a cross-task benchmark.

Events are measured at saved control states. Native substep contacts and threshold crossings between observations are not reconstructed. Episodes stop at first joint success or the horizon; post-success retention is censored, and terminal success matching eventual success follows the stopping rule. Threshold-conditioned subsets and lost-success subsets are selected outcomes, not causal mediators. Empirical bootstrap bounds do not resolve model-population uncertainty. The archive lacks a physical-robot study and a new-policy intervention that repairs either failure class.

A prospective extension should hold model and compute budget fixed while manipulating execution cadence and observation context separately, freeze independent initial states, and test component attainment together with task success. That experiment would distinguish candidate explanations more directly. It has not been executed here and is not counted as evidence. Our present result is narrower: diagnose component attainment and initialization before treating fewer asynchronous failures as better coordination or more frequent replanning as better control.

The computational record contains episode-level event tables, source-file fingerprints, all primary category transitions and all nine sensitivity cells. Summary scripts reproduce counts and intervals without a neural runtime. Original-state auditing additionally requires the preserved NPZ archive; the numerical tables alone do not independently reconstruct physics or imagery. Language-model assistance was used for analysis code, literature checks and manuscript drafting. Computed claims were checked against the original state records and the documented verification outputs; responsibility for the final manuscript remains with the human authors.

## Conclusion

Requerying a fixed chunked policy can lose task completion predominantly by losing component attainment, even while asynchronous failures become less frequent. Initial tolerance satisfaction and evaluation strata further change the apparent failure composition. These observations motivate paired, initial-state-aware trajectory auditing and preserve the distinction between an observed failure category, a causal mechanism and a successful corrective method.

## References

[1] Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, and Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. In Robotics: Science and Systems, 2023. 10.15607/RSS.2023.XIX.026.

[2] Chang Dong, Mehdi Hosseinzadeh, King Hang Wong, Lingqiao Liu, Francois Fraysse, Feras Dayoub, and Minh Hoai. ProTracer: Proprioception-guided failure diagnosis in robot manipulation, 2026. Version 2, 14 October 2026.

[3] Haoxu Huang, Tongsam Zheng, Yifan Chen, Jiacheng You, and Yang Gao. Critical interval MSE: Toward reliable offline validation for robot manipulation policies, 2026. Version 2, 13 October 2026.

[4] Filippo Lazzati, Kyle Stachowicz, William Chen, Alberto Maria Metelli, Andrew Wagenmaker, and Sergey Levine. Why does action chunking improve behavioral cloning performance in robotic control?, 2026.

[5] Ajay Mandlekar, Danfei Xu, Josiah Wong, Soroush Nasiriany, Chen Wang, Rohun Kulkarni, Li Fei-Fei, Silvio Savarese, Yuke Zhu, and Roberto Martín-Martín. What matters in learning from offline human demonstrations for robot manipulation. In Proceedings of the 5th Conference on Robot Learning, volume 164, pages 1678–1690. PMLR, 2022.

[6] Junnan Nie, Jiayi Li, Chenghao Liu, Junyi Lao, Jiachen Zhang, Tianle Zhang, Liang Lin, and Songfang Huang. PACE: Phase-aware chunk execution for robot policies with action chunking, 2026. Version 3, 27 September 2026.

[7] Vasumathi Raman, Alexandre Donzé, Mehdi Maasoumy, Richard M. Murray, Alberto Sangiovanni-Vincentelli, and Sanjit A. Seshia. Model predictive control with signal temporal logic specifications. In 53rd IEEE Conference on Decision and Control, pages 81–87, 2014. 10.1109/CDC.2014.7039363.

[8] Michael Zeng, Abhinav Agarwal, Ajay Bati, Brian Lee, Siddharth Ancha, and Russ Tedrake. Revisiting open-loop execution in robotics: Toward reactive, higher-performing policies, 2026. Version 2, 19 August 2026.

[9] Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn. Learning fine-grained bimanual manipulation with low-cost hardware. In Robotics: Science and Systems, 2023. 10.15607/RSS.2023.XIX.016.
