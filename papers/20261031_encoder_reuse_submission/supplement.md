# Diagnostic supplement: spatial scope, task completion and closed development sequences

Prepared 31 October 2026 for the revised capability–cost manuscript. This supplement reanalyzes saved records. The diagnostic analysis adds no training, policy queries, simulation or new simulator-image observations. The intact companion draft at `papers/20261019_capability_envelope_resource_study_v1/` remains a historical manuscript, not an independent replication of the retained capability–cost observations.

## S1. Evidence ownership and analysis units

The retained home-state outcomes, native ACT follow-up, serving records and standalone encoder export are shared with the earlier capability-envelope draft. Their reuse provides context, not additional independent evidence. The supplementary diagnostic strata below address spatial sensitivity and failure interpretation. Counts are kept within their original protocols. An episode under one condition is not an independent initial-state cluster when the same root is crossed with other conditions or policies. Optimizer-seed labels do not establish independent training-data sources or population-level algorithm performance.

The task succeeds only when planar position error is at most 15 mm and absolute wrapped yaw error is at most 5 degrees at the same saved state. Reaching each threshold at different times is insufficient. This simulator-specific criterion differs from the standard PushT overlap benchmark. No physical robot, calibrated camera deployment or cross-task generalization claim follows from these records.

## S2. Historical spatial scan

The exploratory scan contains two fixed policy instances, 38 conditions and 20 shared roots (32000–32019): 1,520 registered episodes, of which 1,516 are valid. Its 76 model–condition rows are reproduced in `SPATIAL_SCAN_COUNTS.csv`. Four exclusions concern the same initially successful root, 32016, under object Y−40 mm and target Y+40 mm for both policies. These inherited exclusions are retained explicitly.

Regular offsets are 10, 20 and 40 mm, crossed with displacement direction and intervention type. The asymmetric target X−51.7 mm probe is separate. The scan has no 30 mm condition; interpolating a 30 mm result or pooling it with the later teacher screen would change the evidence. Historical ACT-A2 is distinct from the later native ACT instances trained at seeds 7101/7102.

| Condition | Historical ACT-A2 | Original diffusion |
|---|---:|---:|
| Home | 19/20 | 18/20 |
| Object X+40 mm | 13/20 | 11/20 |
| Joint X+40 mm | 1/20 | 1/20 |
| Target X+40 mm | 0/20 | 0/20 |
| Target X+20 mm | 4/20 | 15/20 |
| Target X−20 mm | 9/20 | 13/20 |

The contrast between object-only, target-only and joint displacement demonstrates intervention-dependent sensitivity in the tested instances. Directional differences prevent a universal ordering of the policies or a monotonic, symmetric capability envelope. There are 20 shared root clusters, not 1,516 independent roots. Any historical Wilson intervals remain pointwise descriptive intervals; this revision does not recompute simultaneous coverage or infer an independent perturbation-test population.

## S3. Complete negative teacher screen and the position–pose distinction

The frozen original DDPM100 screen crosses four opened development roots with home and four target-only shifts of 30 mm. All 20 units are valid. There is one prescribed stochastic realization per root and no replacement initial state or best-of sampling.

| Condition | Valid | Position threshold reached | Full task success | Position reached, task failed |
|---|---:|---:|---:|---:|
| Home | 4 | 4 | 3 | 1 |
| Target X−30 mm | 4 | 2 | 0 | 2 |
| Target X+30 mm | 4 | 2 | 0 | 2 |
| Target Y−30 mm | 4 | 1 | 0 | 1 |
| Target Y+30 mm | 4 | 3 | 3 | 0 |
| Total | 20 | 12 | 6 | 6 |

The frozen development gate requires at least 3/4 home successes, at least 12/16 shifted successes, at least 2/4 in every shifted direction and all units valid. Home meets its count threshold, whereas shifted success is 3/16 and three directions have no successes. The result remains `TEACHER_OR_TASK_NOT_QUALIFIED`. This is a complete negative screen, not a missing-data result. It does not prove physical unreachability or failure of every possible teacher or student.

Six failures reach the position threshold without simultaneous yaw completion: roots 20271003 at X+30/Y−30 mm, 20271004 at X−30 mm, 20271006 at X−30/X+30 mm, and 20271007 at home. Reopening all 20 original distance/yaw arrays reproduces these labels. This establishes a failure of the registered conjunction; it does not identify a unique causal defect or show that a yaw-specific controller would fix the failures.

The earlier saved-trace analysis also finds heterogeneous terminal behavior, including both substantial variation near the goal and nearly stationary failures far from it. Sampled Fixed_Jaw/block contact flags are not continuous force or substep contact measurements. Initial-image differences and fixed recorded non-target state support the intended target-only perturbation, but cannot establish semantic goal use or independently reconstruct camera calibration. These image/contact interpretations are inherited analyses, not new visual or native-physics verification in this revision.

The four screen roots also occur in the retained 100-key pool. Root-ID overlap does not establish identical full simulator states, but prevents calling these roots untouched independent confirmation. No relative-action student was trained by this screen; relative-action utility remains untested.

## S4. Incomplete state-mask development comparison

The older P2 registry remains 799 committed observations out of 800 registered units. The unresolved identity is `B_SIMULATION_EXPERT|MASK|7102|20271024|target_y_p030`. It is not imputed, dropped from the registration or replayed by this analysis.

| Source and arm | Observed shifted episodes | Successes |
|---|---:|---:|
| A, FULL | 160 | 10 |
| A, MASK | 160 | 15 |
| B, FULL | 160 | 13 |
| B, MASK | 159, plus one unresolved | 20 |

Source A's observed aggregate difference is +3.125 percentage points, with optimizer-seed effects of +8.75 and −2.5 points. Its inherited root-cluster interval is [−1.875, 8.75] points, and the registered screen fails. The interval is quoted from the earlier analysis rather than recomputed here. Source B's missing unit prevents presenting a completed registered comparison. These data are separate from the historical spatial scan, D1a and the newer formal ACT dose matrix.

## S5. Complete temporal sequence: F3, F4 and the disjoint-pool evaluation

A favorable temporal-ensembling development contrast must be reported with its subsequent learning and independent-pool results. H6 executes a predicted six-action queue; H1 repeatedly executes a head lane; TE aggregates predictions across successive queries. These are different deployment interfaces and query costs.

| Stage | Fixed instance | H6 | H1 | TE | Reading |
|---|---|---:|---:|---:|---|
| F3 development | 6101 | 18/40 | 3/40 | 18/40 | Corrected aggregate: `ensembling_recovers` |
| F3 development | 6102 | 21/40 | 6/40 | 21/40 | Same development pattern |
| Step4 disjoint pool | 6101 | 20/40 | 5/40 | 17/40 | TE recovers much of H1 deficit, but TE−H6 = −7.5 points |
| Step4 disjoint pool | 6102 | 0/40 | 0/40 | 0/40 | All modes at floor; complete pattern `not_confirmed` |

F3's append-only recomputation corrects an aggregate sign error while preserving the original records. Equal observed H6 and TE counts satisfy its frozen development rule; they do not constitute a formal equivalence test.

Between F3 and Step4, F4 trains dense-control and execution-aligned heads at fixed 3,000-update endpoints. On 20 paired development states per instance, H6 counts are 9→1 at seed 6101 and 0→0 at seed 6102, corresponding to −40 and 0 percentage points. All four new-head TE entries are 0/20. The exact learning recipe closes on its negative rule. Different total-loss definitions cannot establish better fit, the old reference is anomalous in that run, and missing archived TE predictions limit mechanistic interpretation. The new heads must not be treated as weight-identical to the original F3 instances.

Step4 evaluates the existing F3 instances on 40 disjoint home states per instance, crossed with all three interfaces (240 episodes). The earlier registration audits disjointness against 25 prior development-pool manifests. Its complete reading remains `not_confirmed`. The informative instance retains much of the head-only recovery, but neither equality with H6 nor agreement at both models is established. The all-zero second instance cannot be omitted. The receipt recount in this revision verifies the full 240/200/240 F3/F4/Step4 episode totals; it does not replay the archived action chunks or independently re-audit pool construction.

## S6. Later diagnostics: useful boundaries, separate tasks

The following records postdate the original drafts. They should remain a brief evidence-status note or a separate diagnostic appendix; they do not expand the primary retained-pool comparison.

**Newer formal ACT matrix.** Doses 24/96 crossed with optimizer seeds 7101/7102 use four fixed-final 5,000-update endpoints. Only 31 of 384 registered evaluations are accepted: 12 successes across four roots. Per-model accepted counts are 2/7, 3/8, 3/8 and 4/8, respectively. Two original units remain UNKNOWN/no replay; exposure for the remaining 351 is unresolved. The observed primary target-X+30 mm subset is 4/8 versus 3/8, a descriptive −12.5-point paired contrast. It is not a completed dose comparison, and neither missingness nor current exposure supports a confirmatory claim. These models are distinct from the S1 short01 native ACT baseline.

Correctly loaded SmolVLA adaptation remains incomplete and supplies no adapted-policy comparison. Historical loading-invalid evaluations are excluded as pretrained baselines. Pi0 preparation supplies no completed policy-performance result in this manuscript.

## S7. Reproduction and limits

The author-side audit reads 2,260 explicitly hashed sources and reproduces the 76 scan rows, 20 D1a labels, P2 registry partition, 680 temporal episode counts and 31-row incomplete ACT extract. It additionally audits a separate CubePlace prediction diagnostic, which is not used as planar-pushing evidence in this supplement. `SOURCE_EVIDENCE_MAP.json` records the exact file bytes, SHA-256 and verification level. `SOURCE_EVIDENCE_MAP.md` distinguishes original receipts, newly decoded arrays, derived extracts and inherited narrative claims.

The scan and temporal recounts decode raw episode receipts; their NPZ arrays are not reopened here. D1a alone receives a fresh array-level position/yaw recomputation. P2 raw-trace verification, ACT original archive validation, statistical intervals, checkpoint bytes and historical pool-disjointness checks are reused at their original identities. This is numerical saved-evidence reproducibility, not independent training or simulator replication. No new interval, significance family, novelty assessment or journal-policy judgment is created by this supplement.


## S8. Numerical material and original-source boundary

The accompanying anonymous numerical archive supplies the unchanged retained-study data and five scripts, plus the separate diffusion behavior table, training-curve summaries and `reproduce_diffusion.py`. The sixth script reconstructs all four recipe effects, discordances, exact reference tests, Holm correction, paired-batch intervals and exhaustive behavior counts from the supplied valid outcome summaries. Original batch groups are the consecutive ten-reset blocks in 86000–86149, with the two registered initial-success exclusions retained. Resampling uses 20,000 draws of 15 batches per seed. It assumes batches can be resampled and does not establish new-cohort or model-population uncertainty.

The numerical archive does not contain model weights, all original NPZ trajectories, every camera observation, teacher pretraining data or a complete simulator/runtime environment. Its README distinguishes portable recalculation from the broader author-side original-source audits. The two cohorts, selected continuations, spatial scan, teacher screen and incomplete development matrices retain separate denominators.
