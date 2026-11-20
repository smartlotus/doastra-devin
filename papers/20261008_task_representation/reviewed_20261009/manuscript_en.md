# Reusing Task-Trained Visual Representations for Compact Visuomotor Policies: Gains and Limitations

**Reviewed empirical draft, 9 October 2026.** The registered P1 cycle is complete. Author identities and declarations are pending author input; this draft has not been submitted. The automatically generated manuscript and frozen experiment records remain preserved in the parent directory.

## Abstract

Reusing a trained visuomotor teacher's representation may reduce deployment cost while retaining useful control, but its value requires comparison with competitive policies trained on the same additional data. We evaluate a frozen teacher encoder (FTE) with a deterministic six-action head in an SO100 planar pushing simulation. The head uses 24 additional successful teacher trajectories; four trajectories provide diagnostic validation. On 100 new valid home initial states shared by all policies, two retained FTE training seeds achieved 50% and 41% success. ImageNet-initialized frozen-encoder behavioral cloning achieved 19% and 10%, and fine-tuned behavioral cloning achieved 16% and 15%. The four paired FTE advantages were 26–34 percentage points, with reset-bootstrap 95% intervals excluding zero. The DDPM-100 teacher achieved 71%, while a fixed-target hold controller achieved 0%. FTE used 11.34 million deployment parameters versus 266.55 million for the teacher, with synchronized warm action-generation medians of 4.68–4.95 ms versus 1,845.21 ms on the same GPU. Separate historical comparisons found improved fitting of correction labels without a success-count advantage, and short teacher assistance without a net benefit. These results support the tested representation-reuse recipes as useful compact policies, while retaining a 21–30 percentage-point capability gap to the teacher. They do not isolate encoder weights as the cause, establish algorithmic novelty, or demonstrate cross-task or real-robot generalization.

## 1. Introduction

Visuomotor policies must balance task capability against inference cost. A large diffusion policy can supply task-trained visual features, yet an inexpensive deterministic action head may lose behavior that the full teacher expresses. This raises three practical questions: whether a compact representation-reuse recipe outperforms reasonable BC recipes using the same new trajectories, whether improved action fitting predicts closed-loop improvement, and what deployment and online-teacher costs accompany the observed capability.

We study these questions in a fixed empirical cycle. The primary comparison holds additional teacher trajectories, observation history, cameras, state information, action labels, execution length and final initial states constant. It compares complete recipes: teacher conditioning and generic ResNet global pooling have different readouts and preprocessing, so this is not an encoder-weight-only intervention. The final comparison evaluates fixed checkpoints selected before any final policy outcome. Historical correction and assistance experiments provide separate negative comparisons rather than extra opportunities to choose a successful final policy.

Our contribution is a bounded comparison with explicit costs and failure limits. FTE outperforms the two tested ImageNet BC recipes at both retained training seeds, despite using a similar parameter count and slightly slower inference than those BC policies. It is much smaller and faster than the DDPM teacher, but less capable. We report these tradeoffs without claiming a new distribution-distillation algorithm.

## 2. Related work

Frozen perception modules are established tools for downstream robot learning. R3M pretrains representations on human video and uses them for policy learning [1]. Our encoder instead inherits knowledge from an existing task-trained teacher; its prior training is an additional resource.

Diffusion Policy models action sequences through conditional denoising [2]. One-Step Diffusion Policy aligns a one-step generator with a pretrained diffusion-policy distribution using a KL-based objective [3]. FTE instead regresses recorded executed action chunks and does not preserve a teacher distribution by construction.

Freeze, Share, Shrink decouples action priors and task conditioning, freezing a pretrained action backbone while learning the conditioning pathway [4]. FTE freezes the teacher conditioning pathway and trains a small deterministic action head. This difference identifies the compared architecture, but does not establish novelty. From Flow to One Step studies multimodal distribution distillation with IMLE [5]. Robot-DIFT distills diffusion-derived perception features and exposes contact-relevant information through a feature pyramid [6]. Our study neither reproduces these methods nor compares their published scores across different benchmarks.

DAgger addresses policy-induced observation distributions through iterative data aggregation [7]. Our historical 52-label correction experiment is much narrower: a small, phase-imbalanced dataset and one fixed continuation budget. Its negative outcome cannot invalidate the method family.

## 3. Task, policies and training data

### 3.1 Simulation and execution semantics

The task is the existing SO100 planar PushT MuJoCo simulation. An action is an absolute two-dimensional mocap target in metres. A policy receives two observation frames, each containing top and side RGB images and five joint-state values, then executes six XY targets before obtaining the next planning window. At the first planning step, the first frame is repeated. The DDPM teacher's served action slice is aligned with these six executed controls.

Success is first simultaneous attainment of planar position error at most 15 mm and yaw error at most 5°. The episode limit is 1,000 steps. Valid final resets start beyond both tolerances and without the specified block–end-effector contact. Each policy uses the same recorded physical state for each reset; state fingerprints are checked before execution.

The contact log records T_block–Fixed_Jaw contact after an environment step. It may miss other robot-body contacts or transient contacts within the step. Failure-stage categories are descriptive trajectory summaries, not verified causal mechanisms. A missing specified contact does not establish an absence of manipulation.

### 3.2 Additional data and inherited knowledge

The fixed additional dataset contains 28 successful teacher trajectories, split by episode into 24 training and four diagnostic validation trajectories. The training set produces 945 legal six-action windows; the validation set produces 223. Anchors are 0, 6, 12, … when six truly executed labels remain. The terminal copied action is excluded. Action normalization uses only training-trajectory statistics and is shared by all student recipes. BC state normalization also uses training episodes only.

The original teacher was already task-trained. Its encoder is not a zero-cost prior, and 24 additional trajectories are not the total data required to learn the complete system from scratch. The teacher's full original training-data provenance and training cost have not been reconstructed. ImageNet initialization also supplies prior training to the BC recipes. Consequently, the experiment matches additional task data, not all historical pretraining resources.

### 3.3 FTE and ImageNet BC

FTE retains the teacher's frozen conditioning encoder and its deployed preprocessing, discards the denoising U-Net from student deployment, and trains a 266-input, two-layer 256-wide MLP with LayerNorm and GELU. The output is six two-dimensional actions. Its head has 138,252 parameters; the total deployed model has 11,335,340. The two existing seeds, 6101 and 6102, are reused without final-test tuning. The selected full-stage checkpoint contains 3,000 updates. The separate 1,000-update fixed-window pilot is a screening/training-cost item; inspection of the implementation confirms that the full stage initializes its own head rather than accumulating the pilot's weights.

ImageNet-Frozen BC and ImageNet-Finetuned BC share an ImageNet-initialized ResNet18 across both cameras and frames. Four 512-dimensional globally pooled image features are concatenated with both five-dimensional joint states. The 2,058-dimensional input feeds a two-layer 256-wide LayerNorm/GELU MLP. RGB images are scaled from uint8, resized to 224×224 with bilinear interpolation, and normalized with ImageNet channel statistics. The two BC recipes each have 11,773,516 deployment parameters. In the frozen arm only the 597,004 head parameters train; in the fine-tuned arm the backbone and head train. Both arms keep BN running statistics in evaluation mode; BN affine parameters train only in the fine-tuned arm.

Both new recipes use two fixed seeds, 3,000 AdamW updates, effective batch 64, microbatch eight with eight-step gradient accumulation, float32, constant head learning rate 3×10⁻⁴, fine-tuned-backbone learning rate 10⁻⁵, zero weight decay and normalized SmoothL1 beta 0.02. The endpoint is fixed regardless of validation or final outcomes. Different representation dimensions and readouts preclude attributing the comparison solely to teacher weights.

## 4. Evaluation and measurement protocol

### 4.1 Fixed final comparison and hold diagnostic

The final comparison uses 100 new valid home initial states, screened from the predeclared seed interval beginning 20271001. Rejected probes are recorded. Eight fixed policy instances share these states: two FTE seeds, four BC instances, DDPM-100 and hold, yielding 800 valid committed episodes. No final-state score selects a checkpoint or expands the sample. The separate 40-state hold diagnostic reuses the earlier recovery-screen initial states and is not counted as a new final test.

Hold captures the initial mocap XY target and repeats it throughout the episode. An absolute zero vector would represent a different target, not holding still. Object/effector displacements and first attainment of success are recorded. Hold outcomes are retained, rather than removed from another policy's denominator.

Technical interruption does not become a policy failure. One teacher attempt stopped on a CUDA out-of-memory error after 50 completed episodes; the interrupted episode was restarted from its fixed initial state and inference seed, while complete units remained intact. A separate admission failure was caused by unused CubePlace dependencies in a P1-only run. Its verified operational revision preserved all relevant PushT inputs, original configuration, source history and budgets. These repairs changed neither policies nor the registered sample.

### 4.2 Statistics

Each trained model is reported separately. Success intervals are 95% Wilson intervals over reset outcomes. Paired contrasts count candidate-only wins and reference-only wins on identical initial states, with two-sided exact McNemar tests and 10,000 paired reset-bootstrap draws using fixed bootstrap seed 7301. The bootstrap resamples initial states, not training seeds. The four FTE–BC contrasts are the principal recipe comparisons; teacher and hold contrasts provide reference capability and diagnostic context.

All statistical intervals are conditional on the tested models and reset distribution. Two training seeds do not support precise inference over training randomness, and 200 evaluations of two models are not 200 independently trained replicates. We do not report a seed-pooled binomial interval. The principal McNemar results also remain below 0.001 after a four-comparison Bonferroni adjustment; this sensitivity check does not change the prespecified estimates or resolve the limited seed population.

### 4.3 Costs

The unified protocol uses the same RTX 5060 Laptop GPU, PyTorch 2.10.0+cu128, float32, batch-one raw two-frame/two-camera input and physical six-action CPU-array output. Device synchronization bounds each call. One first-call measurement is followed by 10 warmups and 100 measured warm calls on one fixed training observation window. Rendering, physical motion and control-loop scheduling are excluded. The same raw observation is supplied to each recipe; each recipe retains its own preprocessing. Cold model loading and first-call times are separate from warm p50/p95.

Parameter counts include visual encoders, not just action heads. CUDA peak allocated/reserved memory includes loading and first-call behavior because peak statistics are reset before construction; it is not a measurement of steady deployed residency. FTE construction temporarily loads the full teacher before removing its U-Net, so its loading peak need not shrink in proportion to its deployed parameter count. The teacher internally generates a 16-action sequence and serves the registered six-action slice; FTE/BC directly produce six actions. The cost comparison therefore matches raw input and served output scope, not identical internal computation. Each model is loaded in a separate stage process. The original teacher-training cost remains unknown. These measurements do not establish robot-loop frequency, energy consumption or whole-system training efficiency.

## 5. Results

### 5.1 Same-data final capability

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


FTE achieved 50% and 41%, compared with 19% and 10% for frozen BC and 16% and 15% for fine-tuned BC. Thus both FTE seeds outperformed both corresponding competitive recipes on the fixed final states. The four paired differences range from 26 to 34 percentage points, with reset-bootstrap intervals above zero.

| FTE minus seed-matched BC | Difference (pp) | Paired bootstrap 95% interval (pp) | Wins / losses | Exact McNemar p |
|---|---:|---:|---:|---:|
| FTE 6101 − imagenet_frozen 6101 | +31 | 19.0 to 42.0 | 38/7 | 3.12e-06 |
| FTE 6101 − imagenet_finetuned 6101 | +34 | 23.0 to 45.0 | 38/4 | 5.65e-08 |
| FTE 6102 − imagenet_frozen 6102 | +31 | 21.0 to 42.0 | 35/4 | 3.35e-07 |
| FTE 6102 − imagenet_finetuned 6102 | +26 | 15.0 to 37.0 | 32/6 | 2.43e-05 |


The DDPM teacher achieved 71%. FTE therefore retained useful behavior but fell below teacher capability by 21 and 30 percentage points. The corresponding paired intervals were −33 to −9 and −41 to −19 points. This gap remains visible rather than being traded away in a compression claim. The two FTE success rates differ by nine points; the design does not estimate training-seed variance precisely.

Hold achieved 0/100, with a Wilson upper bound of about 3.7%, and 0/40 in the separate diagnostic set. This supports attributing observed student successes to active control under this protocol, while not proving that incidental dynamics can never succeed outside the sampled states.

### 5.2 Deployment tradeoff

FTE has 11,335,340 deployed parameters versus 266,551,074 for DDPM, a 23.52-fold parameter reduction (95.75% fewer). Warm p50 is 4.68–4.95 ms versus 1845.21 ms, giving observed generation-time ratios of 373.0–394.6×. These savings accompany lower task success.

| Model | Load (ms) | First call (ms) | Warm p50 / p95 (ms) | CUDA peak allocated / reserved (MiB; includes loading) |
|---|---:|---:|---:|---:|
| fte_6101 | 8745.13 | 1025.51 | 4.95 / 10.82 | 1022.3 / 1042.0 |
| fte_6102 | 7225.96 | 842.93 | 4.68 / 5.13 | 1022.3 / 1042.0 |
| hold | 0.01 | 0.31 | 0.01 / 0.02 | 0.0 / 0.0 |
| imagenet_finetuned_6101 | 551.77 | 765.44 | 3.17 / 5.66 | 103.8 / 128.0 |
| imagenet_finetuned_6102 | 585.38 | 814.49 | 3.63 / 7.12 | 103.8 / 128.0 |
| imagenet_frozen_6101 | 365.21 | 761.72 | 3.22 / 5.70 | 103.8 / 128.0 |
| imagenet_frozen_6102 | 374.55 | 742.61 | 3.17 / 5.92 | 103.8 / 128.0 |
| teacher | 7260.21 | 2783.00 | 1845.21 / 1854.90 | 1143.6 / 1248.0 |


The BC policies are slightly faster than FTE at similar parameter scale. The practical FTE advantage in this comparison is greater observed capability, rather than a speed advantage over these BC models. Against DDPM, the much smaller and faster FTE trades away capability. Warm-generation ratios are specific to the fixed timing protocol, with different policy computation graphs; they are not physical task-completion speedups.

BC continuation wall-time records were 726–783 s for frozen BC and 1,699–1,700 s for fine-tuned BC, each for 3,000 updates plus the recorded validation/IO scope. FTE's cached-feature training excludes the cost of teacher-feature extraction and original teacher training. Its separate pilot is additional work. These differences prevent a fair end-to-end training-cost superiority claim from the present ledgers. Full pipeline elapsed time also includes idle interruption and recovery; summed compute ledgers are not that elapsed time.

### 5.3 Preserved historical negative comparisons

On the same 52 collected correction labels, teacher-only continuation had coordinate MAE 3.4794 mm and correction had 1.1858 mm. Each received 1,000 additional updates and achieved 10/20 closed-loop successes. Their paired comparison had two exclusive wins in each direction and net zero benefit. The unchanged original FTE achieved 12/20 in that same round and is a separate reference, not the source of the continuation arm's 3.4794 mm error. Phase imbalance and small sample size limit generalization of this observation.

On the separate 40-state historical assistance screen, original FTE, repeated deterministic student calls and short DDIM-25 teacher assistance each achieved 20/40. Assistance used 91 teacher queries across 18 episodes. Its primary comparison with repeated calls had one exclusive win and one exclusive loss; the reserved confirmation was not executed because the registered screening criterion failed. The control repeats the same deterministic student at the same observation; it does not obtain new feedback before intervening. Equal counts are not equivalence evidence.

Historical assistance retained the full few-step teacher alongside the student. Its 91 queries and longer observed aggregate episode time are reported, but no unified dual-model resident-memory measurement was made. The new FTE-only cost table cannot be used as the deployment cost of teacher-assisted control.

### 5.4 Where FTE fails

In seed6101's 50 failures, the trajectory classifier assigned 24 to rotation completion, 10 to endgame, 11 to approach without recorded specified contact and five to contact without sufficient progress. Seed6102's 59 failures comprised 20, 11, 15 and 13 respectively. These summaries show that failures remain distributed across several behavior segments. They do not identify a unique cause or establish that a single rotation repair would close the teacher gap. The case index preserves all attempts and selects example outcomes by lowest reset seed, without choosing the most favorable rollout.

## 6. Discussion and limitations

The additional-data comparison supports an empirical representation-reuse recipe advantage at the tested model scale. It does not prove that task-trained encoder weights alone caused the improvement: input normalization, representation dimensionality, spatial readout and teacher pretraining also differ. The teacher's unverified original data/cost prevents a demonstration-efficiency claim measured from scratch. All final states are home states in one custom simulation, so a broad spatial-generalization or real-robot claim is unsupported.

The historical correction result suggests that accurate fitting of a small set of encountered labels was insufficient for a net task gain at that budget. It does not distinguish label coverage, execution sensitivity, objective mismatch and closed-loop distribution shift. The current seed-matched final comparison supplies evidence of useful student behavior, not a mechanism experiment that resolves these explanations.

Frozen perception, compact action heads and distribution-preserving distillation all have relevant prior art. We position this report as a focused empirical study and make no novelty claim. Bibliographic metadata and the passages supporting the modest related-work descriptions have been checked against primary pages; comprehensive novelty adjudication remains a separate task.

The study was deliberately bounded. Negative interventions and capability gaps are retained. A separate conditional generative-head comparison, equal-magnitude structured perturbation study and second-task mechanism test are proposed next; no such experiment has been launched by this editorial review, and none is a prerequisite for delivering this report.

## 7. Conclusion

With an existing task-trained teacher available, FTE learned useful compact control from 24 additional teacher-success trajectories. On the shared 100-state final set, it exceeded both tested same-data BC recipes at both retained seeds by 26–34 percentage points. Deployment parameters and warm-generation time were substantially lower than DDPM, while complete-task success remained 21–30 points below the teacher. Historical label-fitting and short-assistance improvements did not produce net task gains. The result is a reproducible capability–cost comparison with explicit boundaries, rather than a new general-purpose distillation method.

## Data, reproducibility and declarations

The reviewed figures and tables are generated from preserved local records. The source index and artifact checksums accompany this draft. Eight hundred trajectory units, fixed initial-state fingerprints, endpoint checkpoints, inference seeds and cumulative budgets remain local. Manuscript/code/table backup to the existing private repository is separate from large-checkpoint disaster recovery; no public dataset or weight release is claimed.

**Authors and affiliations:** pending author-provided names, order, institutions and ORCID identifiers. **Correspondence:** pending author-provided contact. **Funding:** pending confirmation; no unsupported statement of no funding is made. **Author contributions:** pending a human-author contribution record; no contributions are inferred. **Competing interests:** pending author declaration. **Ethics and hardware:** this report concerns simulation; it includes no human teleoperation experiment or real-robot intervention. Institutional wording, if required by the selected venue, remains for the authors to confirm. **AI assistance:** drafting, code inspection, reference checking and artifact construction involved an AI coding assistant; human authors must review accuracy and adopt the selected venue's disclosure requirements. The assistant is not assigned authorship. **Data/code availability:** private local and repository records; public release links are not yet authorized.

## References

1. Suraj Nair, Aravind Rajeswaran, Vikash Kumar, Chelsea Finn, Abhinav Gupta. *R3M: A Universal Visual Representation for Robot Manipulation*. arXiv:2203.12601v3, 2022. [2203.12601v3](https://arxiv.org/abs/2203.12601v3).

2. Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, Shuran Song. *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*. arXiv:2303.04137v5, 2024. [2303.04137v5](https://arxiv.org/abs/2303.04137v5).

3. Zhendong Wang, Zhaoshuo Li, Ajay Mandlekar, Zhenjia Xu, Jiaojiao Fan, Yashraj Narang, Linxi Fan, Yuke Zhu, Yogesh Balaji, Mingyuan Zhou, Ming-Yu Liu, Yu Zeng. *One-Step Diffusion Policy: Fast Visuomotor Policies via Diffusion Distillation*. arXiv:2410.21257v1, 2024. [2410.21257v1](https://arxiv.org/abs/2410.21257v1).

4. Jian Zhou, Sihao Lin, Shuai Fu, Zerui Li, Gengze Zhou, Qi Wu. *Freeze, Share, Shrink: Rethinking the Action Backbone in Diffusion Policies*. arXiv:2511.12101v3, 2026. [2511.12101v3](https://arxiv.org/abs/2511.12101v3).

5. Ju Dong, Liding Zhang, Lei Zhang, Yu Fu, Kaixin Bai, Zoltan-Csaba Marton, Zhenshan Bing, Zhaopeng Chen, Alois Christian Knoll, Jianwei Zhang. *From Flow to One Step: Real-Time Multi-Modal Trajectory Policies via Implicit Maximum Likelihood Estimation-based Distribution Distillation*. arXiv:2603.09415v1, 2026. [2603.09415v1](https://arxiv.org/abs/2603.09415v1).

6. Yu Deng, Yufeng Jin, Xiaogang Jia, Jiahong Xue, Gerhard Neumann, Georgia Chalvatzaki. *Robot-DIFT: Correspondence-Sensitive Diffusion Features for Contact-Rich Robot Manipulation*. arXiv:2602.11934v2, 2026. [2602.11934v2](https://arxiv.org/abs/2602.11934v2).

7. Stephane Ross, Geoffrey Gordon, and Drew Bagnell. *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning*. AISTATS, PMLR 15:627–635, 2011. [Publisher record](https://proceedings.mlr.press/v15/ross11a.html).

## Figure captions

**Figure 1. Inherited task knowledge and new control.** FTE reuses the frozen conditioning pathway of an existing task-trained teacher and fits a six-action head using 24 additional teacher-success trajectories. The inherited teacher pretraining is distinct from new head training; the U-Net is removed from student deployment.

**Figure 2. Fixed-state success and paired advantage.** Left: all eight policy instances on the same 100 valid physical initial states; whiskers are 95% Wilson intervals conditional on these trained models. Right: four seed-matched FTE–BC differences with 95% paired reset-bootstrap intervals. No seed-pooled population interval is claimed.

**Figure 3. Deployment cost, parameters and capability.** Warm synchronized raw-observation-to-physical-action-array latency is plotted against final success. Circle area is proportional to total deployment parameters, including the encoder. The log latency axis spans BC/FTE and DDPM; labels distinguish recipes and training seeds. Loading and first-call behavior are tabulated separately, and the plot is not a robot-loop-frequency claim.

**Figure 4. Matched-budget fitting and closed-loop outcome.** On the same 52 historical student-state labels, teacher-only continuation and student-state correction have coordinate MAE 3.4794 and 1.1858 mm. Both +1,000-update arms achieved 10/20 successes. The unchanged original FTE achieved 12/20 in that round and is displayed separately as a reference with no inferred correction-label MAE. This small, phase-imbalanced comparison supports neither equivalence nor a general rejection of correction methods.
