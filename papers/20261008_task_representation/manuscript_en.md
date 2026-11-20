# Reusing Task-Trained Visual Representations for Compact Visuomotor Policies: Gains and Limitations

**Status:** Complete fixed-cycle empirical manuscript. Author names, affiliations, funding and declarations await the authors. This document does not claim submission readiness or algorithmic novelty.

## Abstract

Compressing a visuomotor policy requires balancing deployment cost against closed-loop capability. We study reuse of a task-trained diffusion teacher's frozen visual representation with a deterministic head that predicts six absolute planar control targets. Given an existing trained teacher, the head is trained using 24 additional successful teacher trajectories, with four trajectories reserved for diagnostic validation. Two retained training seeds achieved 11/20 successes on the same development states, compared with 4/20 and 6/20 for historical compact behavioral cloning policies. Student-state correction reduced label error without outperforming equal-budget continuation. On a separate 40-state home screen, the original student, repeated deterministic student calls and short teacher assistance each achieved 20/40 successes. The fixed FTE recipes achieved higher observed success than both same-data BC recipes at both training seeds. Intervals and the small number of trained models limit the strength of this comparison. These findings concern one simulated task and the tested recipes; task-teacher training knowledge is an inherited resource rather than a zero-cost prior.

## 1. Introduction

Large visuomotor policies can supply useful task representations while imposing deployment costs. A compact action head may reuse those representations without retaining the diffusion denoiser. The practical question is whether this combination offers useful closed-loop behavior compared with reasonable compact BC recipes trained on the same additional demonstrations. We also ask whether improved action fitting predicts task improvement, and what parameter, inference and online-teacher costs accompany each policy. We report recipe-level comparisons and bounded negative results. We do not claim a new diffusion-distribution distillation objective.

## 2. Related work

R3M studies transferable visual representations for manipulation [1]; frozen visual encoders with downstream policies are established practice. Diffusion Policy [2] motivates action-sequence generation. One-Step Diffusion Policy [3] explicitly studies one-step diffusion distillation, whereas our deterministic head regresses executed teacher trajectories. Freeze, Share, Shrink [4] examines compact action backbones; From Flow to One Step [5] addresses distribution preservation. Robot-DIFT [6] is relevant to contact-sensitive representations; its supplied abstract/version information supports only a high-level comparison. DAgger [7] addresses policy-induced distribution shift through structured data aggregation. Our small, phase-imbalanced correction test should not be generalized into a rejection of DAgger or teacher correction.

## 3. Task, data and policies

### 3.1 Task and success

The task is the existing SO100 planar PushT MuJoCo environment. Actions are absolute XY mocap targets in metres. Six targets execute before a fresh two-frame observation is used. Success is first simultaneous attainment of planar error ≤15 mm and yaw error ≤5°. Episodes last at most 1,000 steps. Valid evaluation resets start beyond both tolerances and without the specified end-effector contact. The historical contact field measures T_block–Fixed_Jaw contact after each environment step; absence of this record does not prove absence of manipulation or other robot contacts.

### 3.2 Demonstrations and inherited knowledge

The fixed split contains 24 training and four diagnostic validation teacher-success episodes. Labels are the six truly executed actions at anchors 0,6,12,… with a full six-step target remaining. Anchor zero repeats the first observation; the terminal pseudo action is excluded. Action statistics use training episodes only and are shared across recipes. Evaluation states are never used for training or checkpoint selection. The task-trained teacher and its original training data/cost are inherited resources. Their complete historical training provenance remains unverified and is reported as unknown, not zero.

### 3.3 FTE and competitive BC

FTE freezes the teacher conditioning encoder, removes the denoising U-Net from student residency, and uses the retained two-layer 256-wide LayerNorm/GELU MLP to predict six 2D actions. Both existing FTE seeds are reused without further tuning. ImageNet-Frozen BC and ImageNet-Finetuned BC share one ImageNet ResNet18, global-average-pooled features from two cameras and two frames, both joint states, and the same two-layer 256-wide MLP design. RGB inputs are resized to 224 pixels and normalized using ImageNet statistics. BN running statistics stay in evaluation mode in both BC arms; fine-tuning updates backbone parameters including BN affine parameters. Generic GAP and teacher conditioning readouts differ, so the comparison is not a teacher-weight-only causal intervention.

Both new recipes use seeds 6101 and 6102, 3,000 AdamW updates, effective batch 64 via eight microbatches of eight, float32, head learning rate 3e-4, fine-tuned-backbone learning rate 1e-5, zero weight decay, and normalized SmoothL1 beta 0.02. The fixed endpoint is selected regardless of validation or final-test score. No hyperparameter sweep is performed.

## 4. Experimental protocol

### 4.1 Existing development and negative comparisons

The historical FTE development scores are 11/20 for each retained seed. Historical BC scores are 4/20 and 6/20; these comparisons change multiple factors and provide context. The correction comparison yielded 10/20 for correction and 10/20 for teacher-only continuation, against 12/20 for the original FTE in that round. The 52 correction labels were phase-imbalanced; the label-coordinate MAE reduction from about 3.48 to 1.19 mm did not imply improved closed-loop success. In the 40-state recovery screen, all three policies achieved 20/40; teacher assistance used 91 queries and had one exclusive win and one exclusive loss against the repeated-call control. The latter repeats the same deterministic student at the same observation and is not an increased-feedback-frequency replanner. The unqualified reserved confirmation was correctly not run.

### 4.2 Hold and unified final evaluation

The fixed-target hold policy succeeded on 0/100 final states. All outcomes are retained; FTE–hold paired differences are reported below. On the historical diagnostic states, hold succeeded on 0/40; the paired comparison with the preserved historical FTE is +50.0 pp. The hold controller captures the initial mocap XY target and repeats it throughout the episode. It does not send a zero vector. Object and end-effector displacements and first success steps are recorded. The final protocol fixes 100 new valid home initial states shared by eight policy instances: two FTE, two frozen BC, two fine-tuned BC, the DDPM-100 teacher and hold, for 800 episodes. Initial physics fingerprints are checked for every policy/reset pair. Technical interruption creates a missing unit to resume, never a policy failure. No result-dependent sample expansion is allowed.

### 4.3 Statistics and costs

We report each trained model separately, Wilson intervals over reset outcomes, paired win/loss counts, exact two-sided McNemar tests and fixed-seed paired bootstrap intervals. Reset intervals are conditional on two specific trained models per recipe and do not provide population inference over training seeds. Two seeds ×100 states are not 200 independent trained-model replicates. Cost measurements use the same hardware, float32, raw input shapes and synchronized raw-observation-to-physical-action-array scope. Model load, first call and warm p50/p95 are separate. Total parameters include visual encoders; original teacher training cost and historical assistance query cost are disclosed. These timings are not robot-loop control frequencies or full experiment wall time.

## 5. Results

### 5.1 Main fixed comparison

| Policy / training seed | Successes / states | Success rate (95% Wilson interval) | Total parameters | Warm p50 / p95 (ms) |
|---|---:|---:|---:|---:|
| fte_6101 | 50/100 | 50.0% (40.4–59.6%) | 11,335,340 | 4.95 / 10.82 |
| fte_6102 | 41/100 | 41.0% (31.9–50.8%) | 11,335,340 | 4.68 / 5.13 |
| imagenet_frozen_6101 | 19/100 | 19.0% (12.5–27.8%) | 11,773,516 | 3.22 / 5.70 |
| imagenet_frozen_6102 | 10/100 | 10.0% (5.5–17.4%) | 11,773,516 | 3.17 / 5.92 |
| imagenet_finetuned_6101 | 16/100 | 16.0% (10.1–24.4%) | 11,773,516 | 3.17 / 5.66 |
| imagenet_finetuned_6102 | 15/100 | 15.0% (9.3–23.3%) | 11,773,516 | 3.63 / 7.12 |
| teacher | 71/100 | 71.0% (61.5–79.0%) | 266,551,074 | 1845.21 / 1854.90 |
| hold | 0/100 | 0.0% (0.0–3.7%) | 0 | 0.01 / 0.02 |


### 5.2 Paired outcomes

- fte_6101_vs_imagenet_frozen_6101: +31.0 percentage points, 38 wins and 7 losses; paired bootstrap 95% interval 19.0 to 42.0 pp.
- fte_6101_vs_imagenet_finetuned_6101: +34.0 percentage points, 38 wins and 4 losses; paired bootstrap 95% interval 23.0 to 45.0 pp.
- fte_6101_vs_hold: +50.0 percentage points, 50 wins and 0 losses; paired bootstrap 95% interval 40.0 to 60.0 pp.
- fte_6101_vs_teacher: -21.0 percentage points, 10 wins and 31 losses; paired bootstrap 95% interval -33.0 to -9.0 pp.
- fte_6102_vs_imagenet_frozen_6102: +31.0 percentage points, 35 wins and 4 losses; paired bootstrap 95% interval 21.0 to 42.0 pp.
- fte_6102_vs_imagenet_finetuned_6102: +26.0 percentage points, 32 wins and 6 losses; paired bootstrap 95% interval 15.0 to 37.0 pp.
- fte_6102_vs_hold: +41.0 percentage points, 41 wins and 0 losses; paired bootstrap 95% interval 32.0 to 51.0 pp.
- fte_6102_vs_teacher: -30.0 percentage points, 6 wins and 36 losses; paired bootstrap 95% interval -41.0 to -19.0 pp.

### 5.3 Action fitting and intervention limits

The correction and recovery comparisons demonstrate limits of the tested local interventions. Label fitting improved without a net task gain, and the tested short assistance added teacher cost without net success improvement. Neither result establishes that all correction or assistance methods fail. Unrecorded specified contact and coarse trajectory stages are descriptive diagnostics, not causal mechanism evidence.

## 6. Discussion and limitations

The fixed FTE recipes achieved higher observed success than both same-data BC recipes at both training seeds. Intervals and the small number of trained models limit the strength of this comparison. The work is restricted to one custom simulation, successful teacher-generated demonstrations, two training seeds per recipe and a home-state test. It does not establish broad spatial generalization, real-robot transfer, a universal compression advantage or algorithmic novelty. Differences in encoders, pooling, normalization and head inputs preclude attribution to task-trained weights alone. Unknown original teacher-training cost limits whole-system efficiency conclusions. Small effect differences may remain unresolved at the fixed sample size. Hold successes, negative outcomes and interrupted units remain visible. Conditional long-term experiments are separate and cannot become prerequisites for completing this P1 report.

## 7. Conclusion

The fixed FTE recipes achieved higher observed success than both same-data BC recipes at both training seeds. Intervals and the small number of trained models limit the strength of this comparison. A complete fixed-cycle report is delivered regardless of the sign of the final comparison. Future work may compare a compact conditional generative head, test equal-magnitude perturbations with different directions and temporal structures, and examine a second contact task, but these are hypotheses rather than established findings.

## Data and reproducibility

The recipe, exact local input checksums, common reset-state records, full training-state checkpoints, per-unit trajectories and analysis code are retained locally. Public dataset/checkpoint release has not been authorized. Preparation is separated from launch. `scripts/run.ps1 fte-module research.p1_closeout.pipeline status` is read-only. Named BAT launch/pause/resume/monitor entries control the fixed run. Final artifacts are rebuilt from committed unit receipts; incomplete comparisons stop rather than fabricate rows. The accompanying evidence map lists original reports and pending stages.

## References

1. R3M: A Universal Visual Representation for Robot Manipulation. CoRL 2022. https://arxiv.org/abs/2203.12601
2. Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. https://arxiv.org/abs/2303.04137
3. One-Step Diffusion Policy. https://arxiv.org/abs/2410.21257
4. Freeze, Share, Shrink. Supplied plan cites arXiv version 2511.12101v3. https://arxiv.org/abs/2511.12101
5. From Flow to One Step. https://arxiv.org/abs/2603.09415
6. Robot-DIFT. https://arxiv.org/abs/2602.11934
7. Ross et al. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS 2011. https://proceedings.mlr.press/v15/ross11a.html

Bibliographic details and full-text novelty comparisons require verification before submission; cited positioning is inherited from the supplied research plan.
