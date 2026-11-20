# Reusing Task-Trained Visual Encoders for Compact Visuomotor Control: Capability, Cost, and Limits of Behavioral Transfer

Anonymous manuscript — 31 October 2026

## Abstract

Reusing the visual encoder of a task-trained diffusion policy offers a simple route to compact control, but parameter reduction alone does not establish retained capability or transferable recovery. We evaluate a frozen teacher encoder (FTE) with a deterministic action head in a custom simulated SO100 planar pushing task. With 24 additional demonstrations, two fixed heads achieve 50% and 41% success on 100 shared home states. A same-graph intervention replacing the complete visual weights with one fixed untrained realization reduces success to 4% and 10%; paired trained-minus-untrained differences are 46 and 31 percentage points, with pointwise 95% intervals [36,56] and [21,41]. FTE deploys 11.34 million parameters versus 266.55 million for the teacher. Historical synchronized generation is 83–88 times faster than DDIM25, at a 24–33-point success deficit. Two separately trained native ACT endpoints achieve 34% and 33%; none of the four ACT–FTE contrasts crosses the six-test Holm threshold. In a separate four-seed diffusion-recipe analysis, mean success increases from 3.21% to 13.34% between 1,000- and 4,000-update recipes, while dominant positional failures remain; duration and learning-rate schedule change together. Corrective-imitation studies further show that improved label fitting and selected-state recovery need not yield full-reset benefit. These results characterize conditional visual-weight attribution and capability–cost tradeoffs for fixed recipes. They do not establish independent generalization, a universally superior architecture, or a unique failure mechanism.

## Introduction

Diffusion policies generate expressive conditional action sequences through iterative denoising [1]. Their deployment cost motivates a simpler question when a task-trained teacher already exists: how much useful control survives if its visual conditioning is retained and its action generator is replaced by a compact deterministic head? This choice avoids training a new generative student, but may discard behavior that the teacher's iterative generator supplies.

Three questions guide our study. Does representation reuse outperform practical compact behavioral cloning (BC) recipes trained on the same additional demonstrations? Do inherited visual weights contribute beyond the teacher's conditioning architecture? What capability and recovery limitations accompany the measured deployment savings? These questions separate a practical recipe comparison from an intervention on visual weights and from a diagnosis of closed-loop behavior.

We evaluate a frozen teacher encoder (FTE) and a small six-action multilayer perceptron in one SO100 planar pushing simulator. The historical compact policies share 24 additional training trajectories, action labels, observation history, task definition, and execution horizon. The later ACT comparison uses the same trajectories and execution horizon but its native current-frame input and longer prediction chunk. ImageNet and R3M BC use different readouts and preprocessing, so their comparison with FTE measures complete recipes. A separate control holds FTE's conditioning graph and training schedule fixed while replacing its complete visual weights with one untrained realization. The historical 13 policy instances and two separately trained ACT instances are evaluated on the same 100 physical initial states, with original and follow-up cohorts distinguished in the statistical protocol. The ACT comparison preserves its native temporal interface and is separately defined below.

The study makes four empirical contributions:

• A paired capability comparison shows FTE gains of 26–34 percentage points over the tested ImageNet BC recipes. The same-graph control supports a contribution from inherited complete visual weights relative to one fixed untrained initialization.

• A common serving-cost protocol quantifies parameter count, warm generation, and cold-start memory against both DDPM100 and DDIM25, exposing a substantial capability deficit despite faster generation.

• Failure trajectories and separate correction studies distinguish improved label fitting and selected-state recovery from full-reset benefit. The observed negative results constrain recovery claims without identifying a unique failure mechanism.

• A separate four-seed training-recipe reanalysis and linked diagnostic supplement preserve improved, negative and incomplete evidence without pooling distinct cohorts or treating local recovery as independent generalization.

The contribution is a controlled empirical deployment comparison. Representation reuse and deterministic regression are established practices; the evidence here concerns their capability–cost tradeoff and conditional visual-weight attribution in this task.

This revision synthesizes the completed retained-state study with a newly audited analysis of previously completed diffusion recipes. The linked diagnostic supplement organizes spatial and temporal observations from the same research program. Earlier local drafts reused several of these observations; their redistribution across manuscript and supplement does not create independent replication. No new neural training or closed-loop evaluation was performed for this editorial revision.

## Related Work and Scope

### Reusing visual representations for control

R3M establishes frozen visual representations learned from human video as perception modules for downstream policy learning [2]. The expanded Diffusion Policy article evaluates frozen ImageNet and R3M encoders in its real-world Push-T study (Sec. 6.1.2 and Table 6) [3]. These results motivate distinguishing inherited representation learning from the additional demonstrations used to train a downstream controller. They do not supply numerical baselines for our custom SO100 simulator or its distance–yaw success criterion.

Task-trained encoder reuse also has direct precedent. The institutional manuscript of Geometry-aware Policy Imitation describes a vision-based PushT implementation that freezes a task-pretrained Diffusion Policy ResNet18 encoder, applies dimensionality reduction, and synthesizes actions through nonparametric geometric flows [4]. Our compact controller instead learns a parametric action-chunk regressor. This difference does not make encoder reuse itself a new algorithm. Robot-DIFT addresses a complementary representation problem: it distills features from a frozen image-diffusion teacher into a deterministic single-pass visual student and exposes multiscale features through a Spatial–Semantic Feature Pyramid Network [5]. Its feature-distillation objective and representation interface differ from directly retaining the conditioning encoder of an existing task-trained control policy.

Our original comparisons with ImageNet- and R3M-initialized behavior cloning change several components together, including readout and normalization. They therefore compare complete recipes. The later same-graph control changes complete visual-encoder weights while holding the conditioning graph and head-training schedule fixed. Its attribution is conditional on that graph, one untrained weight realization, the tested endpoints, and the inherited observation normalizer; it does not identify convolutional features alone or establish a general ordering of task-specific and generic pretraining.

### Reducing action-generation cost

Diffusion Policy generates action sequences through conditional iterative denoising and executes them with receding-horizon control [1]. DDIM changes the sampling procedure without requiring a separately trained student [6]. Consistency Policy accelerates visuomotor action generation through consistency distillation [7], while One-Step Diffusion Policy trains a single-step generator to approximate a pretrained policy distribution [8]. Hybrid Consistency Policy combines a stochastic sampling prefix with a consistency jump [9]. These methods show why comparison with a long DDPM sampling schedule alone cannot establish the deployment frontier.

Compression and architectural decomposition provide further alternatives. LightDP combines denoising-network compression with consistency distillation [10]. Freeze, Share, Shrink pretrains an observation-free action backbone, freezes it during downstream conditioning adaptation, and studies smaller diffusion backbones [11]. FTE instead freezes task-trained visual conditioning, removes the denoiser from deployment, and fits a deterministic head to archived executed commands. Its supervision is neither distribution-matching distillation nor an observation-free action prior. Single-pass prediction, deterministic regression, and component reuse are established design choices; our contribution is their measured capability–cost tradeoff and bounded attribution in one task. The retained-state DDIM25 comparison strengthens this local comparison, but neither it nor cross-task published scores establishes superiority over trained generative students.

### Action chunks and corrective imitation

ACT predicts action chunks with a transformer-based imitation policy [12]. Our native ACT follow-up is a fixed training and serving recipe with the disclosed observation horizon, action horizon, update budget, and absence of temporal ensembling. It is an architectural comparator within the study, rather than a bound on the ACT family. Matching additional demonstrations does not match inherited information or total training resources.

DAgger addresses the distribution mismatch of imitation learning by obtaining expert labels on learner-induced states [13]. Our small archived correction set is a narrower intervention, and its outcome cannot refute that framework. Representation-based retrieval is also established by VINN [14]; the later residual-memory probes assess specific correction rules and selected continuations before a fresh-reset comparison. We distinguish improved offline fitting, recovery from selected states, and full-reset task success. These outcomes answer different questions, and none alone identifies representation capacity, multimodality, or distribution shift as the unique cause of failure.

## Task, Data, and Policies

### Observation, action, and success

The custom MuJoCo simulator contains an SO100 manipulator and a planar T-shaped block. This is a PushT-style task; its distance/yaw success criterion does not reproduce the standard planar PushT overlap benchmark, and its success rates are not directly comparable to that leaderboard. The historical policies observe two consecutive frames, each containing top and side RGB images and five joint coordinates. ACT instead uses the current frame from each camera and the current five joint coordinates. The first frame is repeated at episode start. Raw images are 224×224 for both teacher and student serving. The teacher declares 224×224 inputs without a resize or crop; BC retains its bilinear resize-to-224 preprocessing. Ground-truth object pose and contact logs are evaluation signals and are not policy inputs.

An action a_t∈ℝ^2 is an absolute planar mocap target in metres, not a displacement vector. Each planning call supplies

Aₜ = (aₜ, …, aₜ₊₅)    (1)

and six controls execute before the next observation window. Predicting action chunks is also used in ACT [12]. The original H6 controls do not evaluate its transformer; the new ACT follow-up trains that baseline with a 16-action prediction chunk and executes its first six targets without temporal ensembling. The teacher produces 16 raw actions and serves the registered slice [1:7]; the compact policies directly produce six targets. These output scopes match at the serving interface, although their internal computations differ.

Let d_t be planar block–goal distance and e_t the absolute yaw error. Success is the first simultaneous attainment

dₜ ≤ 15 mm and eₜ ≤ 5°    (2)

within 1,000 executed controls. Position-only minima do not count as success. Eligible final resets start beyond both tolerances and without the specified initial block–jaw contact. Rejected probes are preserved. Hold repeats the initial mocap target; an absolute zero command would be a different control.

### Additional demonstrations and inherited resources

Forty recorded teacher attempts yield 28 qualified successful trajectories, split by episode into 24 training and four diagnostic validation trajectories. The split supplies 945 legal training windows and 223 validation windows. The four diagnostic trajectories do not cover every training condition; two target-displacement conditions have no validation trajectory, so this small split is not a balanced estimate of spatial generalization. Anchors are 0,6,12,… while six truly executed labels remain. The first-frame repeat is legal; terminal copied padding is excluded. Action normalization uses training episodes only and is shared across compact recipes. BC joint normalization also uses training episodes only. No final test state selects an endpoint or changes the training schedule.

The teacher was already trained on the task. Its original full data provenance and training cost have not been reconstructed. Therefore, 24 trajectories describe additional demonstrations, not the data needed to learn the entire system from scratch. ImageNet and R3M initialization are other inherited resources. The comparison matches new task data, not total pretraining information or end-to-end training cost.

![Figure 1. FTE retains task-trained conditioning and replaces iterative denoising with a newly trained six-action head. The teacher's inherited training is distinct from the 24 additional training trajectories.](figure_1_editable.png)

### Compact recipes and fixed endpoints

FTE retains the frozen teacher conditioning encoder and its deployed preprocessing. A 266-input MLP has two 256-wide hidden layers, LayerNorm and GELU, followed by 12 outputs. The head has 138,252 parameters; the encoder-inclusive deployed policy has 11,335,340. The U-Net is removed from student deployment. Two retained optimizer seeds, 6101 and 6102, use fixed 3,000-update full-stage endpoints: AdamW, constant learning rate 3×10^(-4), zero weight decay, batch 64 cached contexts, and normalized SmoothL1 with β=0.02. FTE shuffles the cached-window order and clips the global gradient norm at 10. A preceding 1,000-update pilot is separate screening cost; the full stage initializes its own head rather than inheriting pilot weights.

FTE's shared ResNet18 uses GroupNorm [15], a 32-keypoint spatial-softmax readout [16], a 64-dimensional learned projection and ReLU. Four camera/frame outputs and ten joint coordinates form its 266-dimensional conditioning. Both BC recipes instead share a ResNet18 [17] initialized with ImageNet weights [18]. Four globally pooled 512-dimensional features and two five-dimensional joint states form a 2,058-dimensional head input. The head again uses two 256-wide LayerNorm/GELU layers and 12 outputs. Each BC policy has 11,773,516 deployed parameters. Frozen BC trains only the 597,004-parameter head. Fine-tuned BC trains head and backbone. Both preserve batch-normalization running statistics in evaluation mode; only the fine-tuned arm trains backbone affine parameters. BC preprocessing scales RGB to [0,1], bilinearly resizes it, and uses ImageNet channel statistics. Normalization architecture as well as spatial readout and inherited weights therefore differs.

Each new BC training uses 3,000 AdamW updates, effective batch 64, microbatch eight, eight accumulation steps, float32, zero weight decay, and normalized SmoothL1 loss with β=0.02. BC samples windows with replacement and applies no corresponding gradient clip. Head learning rate is 3×10^(-4); the fine-tuned backbone uses 10^(-5). The endpoints are fixed independently of validation and final results. The full teacher retains 266,551,074 parameters and uses the original DDPM100 schedule. Preprocessing, readouts, head inputs and sampling details differ, so these are recipe-level comparisons.

The later frozen-R3M supplement changes the shared encoder to the official R3M ResNet18 weights [2], retaining the original frozen-BC GAP readout, joint normalization, action head, data split and update schedule. Four RGB frames are scaled and normalized using the official 224-pixel route without an additional resize or crop. Its 2,058-dimensional cached contexts are fixed before head training. Each of the same two seeds receives exactly 3,000 updates; no outcome chooses a checkpoint or expands the sample. This is a specific R3M-based BC recipe, not a reproduction of every downstream setting in the R3M paper.

### A same-graph untrained visual control

The additional control reconstructs the teacher's complete RGB encoder, including its spatial-softmax projection, with one fixed initialization seed 42001. All visual parameters remain frozen. GroupNorm, shared two-camera ResNet18, pooling, 64-dimensional projection/ReLU, teacher observation processors and joint coordinates are unchanged. Conditioning remains 266-dimensional: each of two frames concatenates five joints and two 64-dimensional camera features. Both arms therefore retain inherited observation normalization; the comparator is not a system trained from scratch with no inherited resources.

Two new heads use optimizer seeds 6101/6102 and the original FTE trainer: the same 945/223 window/label split, training-only action normalization, independently reset head RNG, shuffled sampling, 3,000 AdamW updates, batch 64, learning rate 3×10^(-4), zero weight decay, SmoothL1 β=0.02 and gradient clipping 10. Saved endpoint sampler order/cursor/RNG match the corresponding original FTE schedules. Initial head construction is deterministically reconstructed; historical step-zero weights were not archived. Eight genuine original conditioning windows reproduce exactly on the same CUDA path, and labels, window order and all joint coordinates are unchanged over the complete cache.

Both endpoints execute on the retained 100 P1 physical states with the original H6/1,000-control task predicate: 200 further episodes, no teacher action queries, no new resets or endpoint selection. The original trained-FTE records supply the references after physical pairing and source checks. This is a later retained-pool weight intervention, not independent confirmation. One untrained encoder realization and two heads do not estimate a population of initialization effects. The control is not timed; no cost value is imputed from FTE.

### A fixed native ACT follow-up

We additionally train two native LeRobot ACT instances [12], seeds 7101 and 7102, on exactly the same 24 training and four diagnostic trajectories. Each observation contains two current RGB views and five current joints. ResNet18 with ImageNet initialization and FrozenBatchNorm feeds a transformer with model width 512, eight heads, feedforward width 3,200, four encoder layers and one decoder layer. A four-layer training CVAE encoder uses latent width 32 and KL weight 10; deployment sets the latent to zero. The model predicts 16 absolute XY targets and serves the first six, with no temporal ensembling. All 51,549,058 parameters are trainable; the native loaded serving object also retains the training-only CVAE parameters.

Every truly executed action can anchor an ACT training window: 5,746 train and 1,345 validation windows, compared with FTE's 945/223 legal six-step windows. Copied terminal padding is masked. Images use fixed ImageNet normalization; action/joint statistics use training rows only and are applied once. No evaluation pose/contact signal, FTE feature, teacher action query or retained outcome enters this training. Equal trajectories therefore do not imply equal supervision exposure, temporal inputs or prior pretraining.

Each seed receives exactly 5,000 logical AdamW updates, microbatch four with four-way accumulation (effective 16), policy/backbone learning rates 10^(-4)/10^(-5), weight decay 10^(-4), gradient clipping 10, 500-step warmup and cosine decay. Sampling is episode-uniform then anchor-uniform with replacement, giving 80,000 logical sampled windows per endpoint. The installed native objective is masked L1 averaged over the fixed batch/chunk tensor, plus KL weight 10. Diagnostic prediction instead uses zero latent and aggregates absolute error over actual valid scalar labels, reporting the full 1,345-window split at steps 0/1,000/2,000/3,000/4,000/5,000 and all 5,746 train windows at the final endpoint. These normalized prediction losses do not share FTE's horizon and objective and are not direct cross-model fitting scores. Validation preserves training RNG and never selects a checkpoint or extends training. Both final hashes were sealed before any retained evaluation. This finite recipe does not establish ACT convergence or its best achievable performance.

## Evaluation and Reproducibility

### Fixed paired final evaluation

The original final comparison used 100 eligible home initial states screened from the predeclared interval beginning at reset seed 20271001. The eight policy instances execute from identical physical states, giving 800 committed episodes. There is no outcome-dependent sample expansion. A separate 40-state hold diagnostic uses historical recovery-screen states and is not added to this final denominator.

Technical interruptions retain committed episodes and remain distinct from policy failures. Operational repairs preserve the fixed policies, states, thresholds, and budgets.

### A separate diffusion training-recipe diagnostic

We analyze eight previously completed diffusion endpoints from a separate demonstration cohort and reset window. This diagnostic is not a common-data FTE baseline and is not pooled with the retained 100-state comparison. Four optimizer seeds, 4301–4304, each have separately trained fixed endpoints at 1,000 and 4,000 updates. The runs share 24 ordered training trajectories and five disjoint validation trajectories, the frozen model/preprocessing configuration, optimizer settings and the first 1,000 sampled-batch identities. Effective batch size is 16 (microbatch four, accumulation four), learning rate is 10^(-4), and warmup is 500 updates. The observation history is two, prediction horizon 16, execution horizon six, and DDPM training uses 100 timesteps. The update count and cosine schedule denominator differ jointly. Consequently, this comparison estimates a training-recipe contrast, not a controlled duration effect or the learning curve of an uninterrupted run.

Each endpoint attempts the same 150 home resets in 15 batches of ten. Two resets satisfy the joint task criterion at initialization and are excluded in all eight cells, leaving 148 valid paired resets per seed: 1,200 attempts, 16 exclusions and 1,184 valid model–reset outcomes. Failed rollouts are retained. Initial object, target, effector and joint states match within each recipe pair. Episode seed fields do not imply independent inference-noise streams: inference state is shared within batches.

We therefore retain the four per-seed effects rather than performing an independent-row pooled significance test. Historical exact paired tests and a separate four-test Holm adjustment are reported as conditional reference calculations, with their independence limitation explicit. Additional exploratory percentile intervals resample the 15 paired batches 20,000 times per seed (fixed seeds 20261031+optimizer seed), preserving within-batch dependence while assuming batch resampleability. They do not establish new-cohort generalization. Trace summaries apply the unchanged 15 mm/5-degree conjunction; position or yaw attainment alone is not a redefined success. The latest CPU audit reconciles all 1,200 trace identities, success labels and eight numbered training logs (20,000 updates in total), without new training or simulation.

### Statistical estimands

The historical 13 policy instances share 100 physical reset states, giving 1,300 outcomes. Two separately trained ACT endpoints add 200 paired outcomes, for 1,500 outcomes across 15 policy instances. The original eight-policy comparison precedes the DDIM25, R3M, and untrained-encoder follow-ups. These supplements reuse an inspected pool; each has fixed endpoints and a separate prospective protocol, rather than an untouched confirmation set.

We report models separately. Wilson 95% intervals condition on each fixed endpoint. Paired contrasts use discordant wins/losses, exact two-sided McNemar tests, and 10,000 paired reset-bootstrap draws with seed 7301. Four Holm families cover four original BC, three sampler, four robot-prior, and two visual-weight contrasts. The two FTE–DDPM100 reference tests are unadjusted. The ACT follow-up adds six contrasts, each seed versus both FTE endpoints and DDIM25, in one new Holm family at α=0.05. Bootstrap intervals are pointwise; no manuscript-wide simultaneous inference across all 21 contrasts is intended. The original four families and two unadjusted reference tests are unchanged. For the visual-weight control, both pointwise lower bounds must exceed zero under the fixed interpretation rule. Two trained heads and one untrained encoder realization do not estimate population-level initialization effects. A nonsignificant difference does not establish equivalence or non-inferiority.

The recorded 24/four demonstration reset identifiers do not overlap the 100 final reset identifiers. This separation concerns the additional task-head dataset; the teacher's historical pretraining data remain unknown. The evaluation protocol was fixed locally, rather than publicly registered. The separate 36 selected continuations, 120 fresh-reset residual outcomes, and three common-cut branches retain their own denominators.

### Common deployment-cost protocol

The historical timed policies use the same RTX 5060 Laptop GPU, PyTorch 2.10.0+cu128, float32, batch-one two-frame/two-camera input. Native ACT was profiled in a separate window with its current-frame input. Exact GPU and software identity is not established by the archived ACT profile records, so those timings do not establish a hardware-matched ACT–FTE speedup. Device synchronization bounds the raw-observation-to-physical-six-action-CPU-array call. One first call, ten warmups and 100 measured warm calls use one fixed training observation window. Each recipe retains its own preprocessing. Rendering, physical motion, scheduling and sensor acquisition are excluded. The measurement does not establish robot-loop frequency, energy use or physical task-completion speed.

Parameter counts include encoders. CUDA peaks are reset before model construction, so allocated and reserved peaks include loading and first-call behavior. FTE temporarily loads the full teacher before removing the denoiser; its initialization peak need not shrink with its deployed parameter count. Construction and cold-call time remain relevant even when steady action generation is fast. Teacher pretraining, FTE and R3M feature caching, and the FTE pilot are additional costs, preventing a whole-system training-efficiency claim.

### Evidence audit and its boundaries

The primary eight-policy evidence audit reopened its 800 NPZ trajectory units and checksum receipts. Later outcome-level records bring the numerical archive to 1,300 model–state outcomes; this does not imply an archive of 1,300 complete raw trajectories. It checks action lengths, H6 cadence, finite values, initial block/goal/joint/effector arrays, first physical success, final outcomes, and all eight cost records. Saved planar coordinates recompute distance; saved signed yaw checks absolute yaw. Success counts, Wilson intervals, paired tests, bootstrap intervals and timing quantiles are reproduced before populating tables. Full object quaternions, every RGB observation and all predicted chunks are not present in these units; no complete pixelwise simulator replay is claimed. This audit establishes consistency of preserved evidence, not independent scientific replication or peer review.

## Results

### Capability on shared home states

Table 1 summarizes the original, sampler and robot-prior policies; the same-graph control is reported separately in Table 7. FTE achieves 50/100 and 41/100 successes, compared with 19/100 and 10/100 for frozen BC, and 16/100 and 15/100 for fine-tuned BC. Each paired FTE–BC difference is positive, 26–34 points, with pointwise bootstrap intervals excluding zero (Table 2). All four tests remain below 0.05 after Holm correction. These results support the tested representation-reuse recipes over the tested same-additional-data BC recipes.

Table 1. Shared 100-state capability and synchronized warm generation. CI: Wilson 95%; parameters include encoders. DDIM25, R3M and ACT are later retained-pool comparisons. ACT timing is reported under its separate protocol in Table 10.

| Policy | Success | CI (%) | Params (M) | p50/p95 (ms) |
| --- | --- | --- | --- | --- |
| FTE 6101 | 50/100 | 40.4–59.6 | 11.34 | 4.95/10.82 |
| FTE 6102 | 41/100 | 31.9–50.8 | 11.34 | 4.68/5.13 |
| Frozen 6101 | 19/100 | 12.5–27.8 | 11.77 | 3.22/5.70 |
| Frozen 6102 | 10/100 | 5.5–17.4 | 11.77 | 3.17/5.92 |
| FT 6101 | 16/100 | 10.1–24.4 | 11.77 | 3.17/5.66 |
| FT 6102 | 15/100 | 9.3–23.3 | 11.77 | 3.63/7.12 |
| DDPM100 | 71/100 | 61.5–79.0 | 266.55 | 1845/1855 |
| Hold | 0/100 | 0.0–3.7 | 0.00 | 0.01/0.02 |
| DDIM25 | 74/100 | 64.6–81.6 | 266.55 | 411/417 |
| R3M 6101 | 3/100 | 1.0–8.5 | 11.77 | 4.73/8.36 |
| R3M 6102 | 5/100 | 2.2–11.2 | 11.77 | 6.75/10.69 |
| ACT 7101 | 34/100 | 25.5–43.7 | 51.55 | separate |
| ACT 7102 | 33/100 | 24.6–42.7 | 51.55 | separate |

Table 2. FTE minus corresponding BC. Pointwise paired-bootstrap CI in percentage points; exact McNemar p adjusted over four BC contrasts.

| Seed, BC | Diff. | CI | Wins/losses | Holm p |
| --- | --- | --- | --- | --- |
| 6101, Frozen | +31 | [19,42] | 38/7 | 6.2e-06 |
| 6101, Fine-tuned | +34 | [23,45] | 38/4 | 2.3e-07 |
| 6102, Frozen | +31 | [21,42] | 35/4 | 1e-06 |
| 6102, Fine-tuned | +26 | [15,37] | 32/6 | 2.4e-05 |

The full teacher achieves 71/100, leaving FTE deficits of 21 and 30 points. Paired FTE-minus-teacher intervals are [-33,-9] and [-41,-19] points. The two fixed FTE heads differ by nine percentage points. Hold achieves 0/100, with a Wilson upper bound of approximately 3.7%, and 0/40 in the separate diagnostic. Active student control is therefore supported under this protocol, without claiming passive success is impossible in every state.

![Figure 2. Capability of eight original and three later sampler/robot-prior instances, plus four original FTE–BC contrasts. The two additional untrained controls are reported separately in Table 7. Reset uncertainty conditions on fixed endpoints.](figure_2_editable.png)

### Deployment savings retain a capability cost

FTE reduces deployed parameters by 95.75% (23.52-fold). Its 4.68–4.95 ms warm medians versus DDPM100's 1,845.21 ms imply 373.0–394.6-fold generation ratios specific to this sampler. Table 3 reports cold-start and memory context.

Table 3. Cold-start behavior and peak allocated CUDA memory, including construction. Values are reported per instance, not combined across seeds.

| Policy | Load (ms) | First call (ms) | Peak (MiB) |
| --- | --- | --- | --- |
| FTE 6101 | 8,745.13 | 1,025.51 | 1,022.3 |
| FTE 6102 | 7,225.96 | 842.93 | 1,022.3 |
| Frozen 6101 | 365.21 | 761.72 | 103.8 |
| Frozen 6102 | 374.55 | 742.61 | 103.8 |
| FT 6101 | 551.77 | 765.44 | 103.8 |
| FT 6102 | 585.38 | 814.49 | 103.8 |
| DDPM100 | 7,260.21 | 2,783.00 | 1,143.6 |
| DDIM25 | 4,108.57 | 438.98 | 1,143.6 |
| R3M 6101 | 323.43 | 14.77 | 136.8 |
| R3M 6102 | 301.39 | 16.75 | 136.8 |

BC is slightly faster than FTE at similar parameter scale. FTE's advantage over BC is observed capability, while its advantage over DDPM100 is lower parameter count and generation cost at lower success. Loading peaks remain close to the teacher because of the construction path. The result therefore supports selective deployment tradeoffs, not a reduction in every form of memory or initialization overhead.

### Standalone encoder export under a separate protocol

The initialization peak in Table 3 reflects the historical dynamic constructor: it loads the full teacher before removing the denoiser. To test whether this overhead is inherent to the deployed policy, we separately export the frozen encoder, action head and required metadata. The standalone constructor builds only the encoder and head; it does not instantiate the action U-Net. Each deployed policy still contains 11,335,340 parameters (45,341,360 parameter bytes). Its required per-model file bundle is 43.270 MiB; the two seeds share the encoder file. This is an inference-only state-dict package that requires Python, LeRobot and PyTorch, rather than a dependency-free compiled executable.

Four fresh-process serving measurements compare dynamic and standalone loading on the same host (Table 4). Peak PyTorch allocated memory decreases from 1,021.730 to 110.866 MiB, an observed reduction of approximately 89.1%. The corresponding reserved peaks are 1,042 and 134 MiB. These allocator measurements are not total process or driver-wide GPU memory; the model parameter reduction and the allocator peak reduction have different denominators. Historical peak values in Table 3 are retained under their original protocol and are not silently replaced by this rerun.

Table 4. Separate fresh-process deployment measurements. Alloc./res.: peak PyTorch allocated/reserved MiB; post-call is a snapshot, not a peak. Warm timings are descriptive because host load was uncontrolled.

| Path, seed | Peak A/R | Post A/R | p50/p95 (ms) |
| --- | --- | --- | --- |
| Dynamic 6101 | 1021.730/1042 | 80.587/130 | 71.32/100.75 |
| Dynamic 6102 | 1021.730/1042 | 80.587/130 | 14.01/26.59 |
| Standalone 6101 | 110.866/134 | 77.438/134 | 7.89/11.74 |
| Standalone 6102 | 110.866/134 | 77.438/134 | 96.03/127.05 |

Eight fixed saved training windows per seed reproduce both conditioning features and all six physical action targets exactly (maximum absolute difference zero; feature tolerance 10^(-6), action tolerance 10^(-7) m, zero relative tolerance). This finite-input check does not establish new closed-loop success, independent generalization or behavior-preserving deployment on another device. The four fresh-process constructor load times are 106.199 and 117.185 s for dynamic loading (seeds 6101 and 6102), versus 10.830 and 92.192 s for standalone loading. First-call times are 8.258 and 3.057 s for dynamic loading, versus 1.215 and 9.127 s for standalone loading. Constructor load time excludes full process startup and follows CUDA initialization and saved-input preparation. These timings vary substantially across processes. We therefore claim the measured loading-memory improvement, not a stable additional latency speedup. The synchronized warm-call measurements in Table 1 remain a separate protocol; neither measures sensor-to-actuator latency or physical robot-loop performance.

![Figure 3. Measured capability–generation-cost frontier, including later DDIM25 and R3M instances. Circle area scales with deployed parameters. This is not a physical control-frequency plot.](figure_3_editable.png)

### A measured accelerated teacher

A separately fixed follow-up retains the original teacher weights and replaces its sampler with DDIM25 at η=0. It adds 100 valid episodes on the same retained P1 physical states, with no new training or checkpoint selection. The original episode seed procedure is retained; scheduler-dependent random-number consumption differs, so this is a serving-recipe comparison rather than a noise-matched NFE intervention. No observed outcome chooses a new sampler or expands its pool.

DDIM25 achieves 74/100 versus DDPM100's 71/100. The paired difference is +3 points with a pointwise 95% interval of [-8,14]; this does not establish equivalence, non-inferiority or improvement. It exceeds FTE 6101 and FTE 6102 by 24 and 33 points, with intervals [14,34] and [23,43] (Table 5).

Table 5. Later DDIM25 minus retained policies. Pointwise paired-bootstrap intervals in percentage points; exact McNemar p adjusted over these three follow-up contrasts.

| Reference | Diff. | CI | Wins/losses | Holm p |
| --- | --- | --- | --- | --- |
| DDPM100 | +3 | [-8,14] | 18/15 | 0.73 |
| FTE 6101 | +24 | [14,34] | 29/5 | 7.7e-05 |
| FTE 6102 | +33 | [23,43] | 36/3 | 1.1e-07 |

The synchronized DDIM25 median/p95 is 411.24/416.78 ms. It retains all 266.55 million parameters. FTE's resulting warm-generation ratios are 83.1 and 87.9, with capability deficits of 24 and 33 points. Thus the compression tradeoff remains visible against a substantially faster teacher; the original roughly 380-fold ratio is specific to DDPM100.

The supplement uses 6,654 attempted calls: 111 timing calls, 6,518 queries for committed episodes, and 25 interrupted or recomputed evaluation attempts. These attempts remain within the fixed allowance.

### A frozen robot-oriented prior in the same BC recipe

The R3M supplement adds 200 episodes on the retained P1 states after their original outcomes were inspected. Both frozen-backbone heads complete their fixed 3,000 updates on the same 945 training and 223 validation windows. Seed 6101 achieves 3/100 and seed 6102 achieves 5/100. Table 6 reports all four predeclared paired follow-up contrasts, with a separate Holm family. Relative to seed-matched FTE, the differences are -47 and -36 points, with pointwise intervals [-57,-37] and [-46,-26]. Relative to frozen ImageNet BC, they are -16 and -5 points; the second interval [-13,3] includes zero.

Table 6. Later R3M minus retained references. Pointwise paired-bootstrap intervals in percentage points; exact McNemar p adjusted over these four follow-up contrasts.

| Seed, reference | Diff. | CI | Wins/losses | Holm p |
| --- | --- | --- | --- | --- |
| 6101, FTE | -47 | [-57,-37] | 0/47 | 5.7e-14 |
| 6101, Frozen BC | -16 | [-24,-8] | 2/18 | 0.0008 |
| 6102, FTE | -36 | [-46,-26] | 2/38 | 4.5e-09 |
| 6102, Frozen BC | -5 | [-13,3] | 5/10 | 0.3 |

Both R3M policies retain 11.77 million parameters and generate actions at medians of 4.73 and 6.75 ms. Feature caching takes 7.02 s and the head trainings take 100.32 and 99.99 s on this host; inherited pretraining is excluded. Across the 192 failures, 73 never register the specified contact, 19 register it without progress, 67 fall in rotation completion, and 33 in endgame. These descriptive buckets have the same limitations as those below. The backbone matches the official tensors. Same-CUDA preprocessing reproduces eight cached contexts exactly; the separate CPU feature discrepancy is 0.002301.

This comparison does not support the hypothesis that simply replacing ImageNet with this frozen robot-oriented prior closes the compact recipe's deficit. It neither rejects R3M broadly nor attributes FTE's advantage exclusively to task-trained encoder weights: FTE retains a different spatial readout, conditioning representation and preprocessing. Physical pairing, action provenance, task attainment, and cost quantiles reconcile with the preserved evidence.

### What survives a same-graph weight intervention

The two untrained-encoder heads achieve 4/100 and 10/100, compared with the retained trained-FTE heads' 50/100 and 41/100. Table 7 reports both trained-minus-untrained effects, without pooling optimizer seeds. Both pointwise paired intervals exclude zero in favor of trained FTE. This supports the inherited complete visual weights over the fixed untrained realization under this graph and training schedule. It does not identify a specific layer, isolate task-specific versus generic pretraining, or remove FTE–BC readout/normalization confounds.

Table 7. Later trained FTE minus the fixed same-graph untrained encoder. CI: pointwise paired reset bootstrap in percentage points; separate two-test Holm family. No untrained-control latency was measured.

| Seed | Trained | Untrained | Diff. | CI | Holm p |
| --- | --- | --- | --- | --- | --- |
| 6101 | 50/100 | 4/100 | +46 | [36,56] | 6.96e-13 |
| 6102 | 41/100 | 10/100 | +31 | [21,41] | 1.23e-07 |

The two untrained-encoder controls retain 11.34 million deployed parameters. Their generation latency was not measured; all timing comparisons concern the 11 policy instances actually timed.

### ACT capability and native serving cost

The two fixed ACT endpoints achieve 34/100 and 33/100 successes on the same retained states (Fig. 4). Table 9 reports all six paired contrasts, including unfavorable comparisons. These intervals condition on the two trained endpoints and 100 inspected states, rather than estimating performance across arbitrary training runs or providing independent confirmation. The ACT recipe differs from FTE in prior training, input history, prediction horizon, trainable capacity and supervised-window exposure, so the comparison concerns whole recipes rather than a transformer-only causal effect.

Across the six registered contrasts, 0 show an ACT advantage and 2 an ACT deficit at Holm-adjusted p<0.05; 4 do not reject the equality null. These are correlated comparisons of fixed endpoints, not independent model-training repetitions, and nonrejection does not establish equivalence. FTE has higher point estimates here, but none of the four ACT–FTE tests crosses the six-test Holm threshold; the pointwise intervals excluding zero in two comparisons do not establish multiplicity-adjusted superiority. All effect sizes and pointwise intervals remain visible rather than selecting a favorable comparison.

Table 8 separates terminal position-only attainment from failures that do not meet the final positional tolerance. ACT7101 has 66 unsuccessful episodes, including 10 that meet the final positional tolerance but not the angular tolerance; ACT7102 has 67, including nine in this position-only category. The remaining 56 and 58 failures do not meet the final positional criterion. These are descriptive terminal categories, not proof of a cause or an absence of physical progress. The saved trajectories retain every intermediate distance/yaw value and executed action; a visit to the broader near-target neighborhood can already occur at reset and is not automatically evidence of a learned approach.

Table 8. ACT failures among 100 retained states per endpoint. Position-only means final distance ≤15 mm but yaw error >5^°; the other failed units do not meet the final position criterion. No success definition is changed.

| Seed | Failures | Position-only | Other failures |
| --- | --- | --- | --- |
| 7101 | 66/100 | 10 | 56 |
| 7102 | 67/100 | 9 | 58 |

Table 9. ACT minus each fixed comparator. Pointwise 95% paired-bootstrap intervals in percentage points; wins/losses and exact McNemar tests with a separate six-test Holm family.

| ACT seed, reference | Diff. | CI | Wins/losses | Holm p |
| --- | --- | --- | --- | --- |
| 7101, fte 6101 | -16 | [-28,-3] | 14/30 | 0.0679 |
| 7101, fte 6102 | -7 | [-20,6] | 20/27 | 0.56 |
| 7101, ddim25 | -40 | [-52,-28] | 7/47 | 1.15e-07 |
| 7102, fte 6101 | -17 | [-29,-5] | 13/30 | 0.0549 |
| 7102, fte 6102 | -8 | [-20,5] | 17/25 | 0.56 |
| 7102, ddim25 | -41 | [-52,-30] | 4/45 | 4.94e-09 |

![Figure 4. Left: fixed-endpoint capability with Wilson 95% intervals, using the same retained physical states. Right: the complete scheduled ACT diagnostic split, weighted by actual valid action elements. Prediction improvement is not a closed-loop success claim; validation did not select endpoints.](figure_act_editable.png)

For deployment we export model-only weights and training-derived normalizers, excluding optimizer state. Each of two fresh processes per seed constructs the native serving object, reports construction and first-call time separately, then performs ten warmups and 100 synchronized batch-one queries on a fixed nonretained training observation. The four runs consume 444 queries and no physics. Construction is not total OS process startup. Each network query predicts 16 targets and serves six; a per-control amortization divides query time by six and does not measure a physical control loop. The loaded native object retains unused training CVAE parameters, so its parameter and file-size records do not claim a maximally pruned ACT implementation. The export-artifact size covers weights/normalizers and their receipt; the tested native factory also requires its pinned configuration, initialization cache and installed runtime. It is not a self-contained portable ACT deployment package or a measured inference-active parameter count.

Table 10. ACT fresh-process serving, both repetitions. Build/first: ms; warm: query p50/p95 ms; peak A/R: allocated/reserved MiB. These allocator values are separate from training memory and from total process GPU usage.

| Seed/run | Build | First | Warm | Peak A/R |
| --- | --- | --- | --- | --- |
| 7101/1 | 13195 | 1607.5 | 14.56/16.53 | 277.7/350 |
| 7101/2 | 10492 | 2576.9 | 15.12/17.97 | 277.7/350 |
| 7102/1 | 9279 | 1464.0 | 15.01/18.36 | 277.7/350 |
| 7102/2 | 8992 | 1658.5 | 14.49/18.06 | 277.7/350 |

Across four fresh-process profiles, ACT warm-query medians range from 14.492 to 15.117 ms and 95th-percentile latencies from 16.528 to 18.361 ms. The native loaded model contains 51,549,058 parameters, including inference-unused training CVAE components. Maximum PyTorch allocated/reserved peaks are 277.706/350 MiB, distinct from training memory or total driver usage. The per-model export artifact and receipt occupy 206,394,735 bytes, with the separately disclosed configuration/cache/runtime dependencies. These measurements exclude physical execution and do not establish a new precise speedup over historical FTE/DDIM25 protocols.

The first ACT training attempt stopped after 2,141 committed updates because of a CUDA allocation error; the failing update remains an uncertain attempted cost, not a policy failure. A separately identified continuation imported the complete 2,000-step state, including optimizer, scheduler, sampler and RNG. All saved semantic metrics for 141 recomputed updates matched exactly; original per-step model hashes and sampled IDs were not available. The new draw sequence matched reconstruction from the stored sampler, and a 145-update bounded qualification crossed the prior failure point. This supports the continuation's recorded semantics, without establishing the OOM cause. Final models still receive exactly 5,000 logical updates each; actual compute includes 141 recomputations and one historical uncertain attempt. All consumed costs are preserved. Thus the two final policies receive 10,000 logical updates in total, while the cumulative record charges 10,142 attempted updates and 162,272 sampled-window reservations. Recorded stage activity totals 6,541.576 s across preparation, both training seeds and evaluation; the earlier 117.262 s engineering smoke is disclosed separately. Replay matching concerns the available semantic metrics, not unavailable original per-step model hashes or sample-ID sequences. Technical recovery does not constitute an additional independent training seed. The preserved training-stage activity is 2805.4 s for seed 7101, including its failed original attempt and continuation, and 2672.2 s for seed 7102. These are recorded stage activity times, including their scheduled diagnostics and checkpoint I/O, not GPU-kernel-only times or end-to-end system training costs; the task teacher's original pretraining remains unknown.

### A longer diffusion recipe improves limited capability

All four diffusion seed-pair point estimates favor the 4,000-update recipe (Table 11). Mean success across fixed models changes from 3.21% to 13.34%, a mean gain of 10.14 percentage points; the sample standard deviation of the four gains is 4.24 points. The descriptive pooled counts are 19/592 and 79/592, with the same 148 reset states repeated across four models. They are not 592 independent initializations. Seed 4301 remains unresolved at this sample size; the point estimates and batch intervals should not be read as an architecture-wide guarantee.

Table 11. Separate diffusion recipes on 148 paired valid resets per seed. CI: exploratory paired-batch bootstrap 95% interval, in percentage points. Holm p retains the historical exact paired-test calculation; inference streams are shared within batches, limiting its independence assumption.

| Seed | 1,000 | 4,000 | Gain | Batch CI | Holm p |
| --- | --- | --- | --- | --- | --- |
| 4301 | 6/148 | 13/148 | 4.73 | [0.00,9.40] | .0923 |
| 4302 | 4/148 | 21/148 | 11.49 | [5.44,18.00] | .000664 |
| 4303 | 4/148 | 18/148 | 9.46 | [4.03,15.44] | .00262 |
| 4304 | 5/148 | 27/148 | 14.86 | [7.43,22.15] | .00004196 |

Offline fitting improves in every pair: final 100-update training-loss means change from 0.056–0.061 to 0.028–0.034, while final validation action L1 changes from 0.159–0.188 to 0.133–0.147. Lower loss accompanies a real but limited behavioral improvement, rather than replacing behavioral evaluation. Figure 5 separates these endpoints from the trajectory evidence.

The longer recipe increases positional-tolerance attainment from 112/592 to 199/592 and joint task success from 19/592 to 79/592. Nevertheless, 393/592 long-recipe outcomes (66.4%) never reach the positional tolerance; another 120/592 reach position without simultaneous angular completion. All 513 valid long-recipe failures reach the 1,000-control timeout. The traces therefore do not support an exclusively final-yaw explanation. No verified contact-event annotations are available for this analysis, so a particular contact mechanism is not inferred. Failure-only final-error medians compare changing survivor subsets and are not used as causal effects.

![Figure 5. Separate diffusion-recipe diagnostic. Left: per-seed success on the same 148 valid resets, with conditional Wilson intervals that do not account for within-batch dependence; eight separately trained endpoints are connected only to show matched seeds. Table 11 additionally reports paired-batch uncertainty. Right: exhaustive trace categories, aggregated descriptively over the repeated reset pool. Position attainment and full simultaneous pose success remain distinct. These data are not pooled with the FTE/ACT retained-state comparison.](figure_diffusion_editable.png)

### What the failure trajectories establish

Among FTE 6101's 50 failures, descriptive buckets contain 24 rotation-completion, 10 endgame, 11 approach-without-specified-contact and five approach-with-contact/no-progress episodes. FTE 6102's 59 failures contain 20, 11, 15 and 13, respectively. The rotation bucket means distance entered a 30 mm neighborhood while yaw never reached 5^°; it does not mean the 15 mm position goal was attained. Endgame means the near-position and angular conditions were encountered separately without simultaneous task success.

The approach-with-recorded-contact/no-progress category denotes episodes with the specified jaw–block contact flag that never entered the 30 mm goal neighborhood; it does not imply zero object displacement. The sampled Fixed_Jaw–T_block flag may miss transient or other-body contact. These categories describe behavior rather than identify its cause.

### Corrective label fitting without a net gain

In a separate historical experiment, teacher-only continuation and student-state correction each receive 1,000 additional updates. The 52 teacher-proposed labels come from twelve FTE rollouts: eleven labels are home-state observations and 41 are observations under four 20 mm target-shift conditions. The labels retain raw teacher lanes [1:7]; they are proposed commands, not executed teacher recovery demonstrations. Only six labels fall in the near-target angular bucket. On these same labels, coordinate MAE is 3.4794 mm for continuation and 1.1858 mm for correction, independently reproduced by CPU inference from the checksum-verified endpoints and cached features. Both trained arms achieve 10/20 on matched home development resets; the unchanged original FTE achieves 12/20 and is shown only as a reference with no assigned correction-label MAE (Fig. 6). This small, phase-imbalanced collection spans different goal conditions from the home-only assessment. The result demonstrates no success-count advantage at this budget; capacity and distribution mismatch remain competing explanations.

![Figure 6. Historical matched-update fitting comparison. MAE belongs to the two trained arms; the unchanged 12/20 FTE is a separate reference. Improved label fitting does not establish a closed-loop advantage at this budget.](figure_4_editable.png)

## Discussion and Limitations

### What the visual-weight control identifies

The original FTE–BC contrasts compare complete recipes with matched additional demonstrations. The later control holds the complete conditioning graph and task-head training schedule fixed while changing the complete visual encoder weights. The resulting contrasts support a contribution from inherited complete visual weights relative to this fixed same-graph comparator. The intervention includes the encoder's learned spatial projection; it does not identify backbone convolutions alone. Sharing the teacher's observation normalizer also leaves inherited information in both arms. Neither this control nor the negative R3M GAP recipe establishes that task-specific pretraining generally beats generic visual pretraining under matched readouts. Encoder reuse and deterministic regression are established practices; the contribution is an empirical capability–cost comparison and its bounded attribution.

### Local correction does not imply full-reset transfer

Later recovery probes concern corrective-trained FTE heads, not the original P1 endpoints. DDPM100 recovers two outcome-selected cut 600 states in 268 and 45 actions within their 400-action windows; the students fail. This shows those states are recoverable, not that all 109 P1 failures share one cause.

Retrieval-based visual imitation is established [14]. A frozen residual memory uses 53 genuine recovery contexts and 313 executed teacher labels, distinct from the 52 proposed correction labels. Two later 3,800-update heads are held fixed. Always-on correction recovers 4/4 selected continuations but retains 1/2 old completions; soft protection gives 2/4 and 2/2; hard nearest-support arbitration gives 4/4 and 2/2. Teacher-support and successful-learner-support hard variants have identical outcomes. These 36 developmental continuations are correlated selected cases, not a population recovery rate.

A prospectively fixed fresh-reset comparison then evaluates base/soft-self/hard-self on 20 resets per head, 120 episodes. Success counts are 14/13/14 and 11/11/10. Across the 40 seed-specific base evaluations, 15 fail. Neither residual variant converts any of these 15 failures into success; hard correction is inactive in 12/15 base failures. The zero-rescue observation concerns these fixed variants and resets. At one later common cut, complete simulator state, input and first prediction are shared: the unmodified base policy satisfies the task criterion after 3 controls, while the single corrected-chunk and persistent-correction variants fail to achieve success within the 180-control evaluation window. After the common 3 controls, yaw is 4.590 degrees for base versus 7.145 degrees after correction. This isolates local first-command harm, not a population effect or encoder diagnosis.

Together, these studies show that better offline fitting and recovery from selected cuts can coexist with no full-reset benefit. Their causes remain unresolved: the comparisons do not isolate action multimodality, representation capacity, or closed-loop distribution shift. The observed local harm motivates evaluating correction timing and old-skill retention before further learning.

### Interpreting the ACT follow-up

ACT adds a trainable transformer-CVAE baseline to a study that previously centered on small direct BC heads. Its results constrain the deployment claim rather than establish an architecture ranking. The shared additional demonstrations do not erase FTE's inherited task training or ImageNet/ACT's own prior information. Complete diagnostic prediction curves provide fitting evidence, while the paired closed-loop outcomes supply the task evidence. Neither low offline loss nor a nonsignificant paired difference proves behavioral equivalence. The fixed no-ensemble, 5,000-update recipe does not bound the ACT family, and the two trained instances do not characterize population-level seed variance. Separate historical and fresh-process timing windows preclude a precise new cross-protocol speedup claim. A fair deployment decision must consider the observed capability, loaded parameters, bundles, allocator peaks and actual training/recovery costs together.

### Remaining scope and publication evidence

All primary final states are home states in one custom simulator. Fresh reset evaluation does not establish spatial out-of-distribution generalization, cross-task transfer or physical-robot performance. Inherited teacher data and compute remain incompletely known. The timing probe uses a single observation window and does not characterize every possible serving workload. Parameter reduction does not imply equal savings in every loading path or in training cost. The separate standalone-export study demonstrates lower allocator peaks for its measured constructor, with finite saved-input equivalence and uncontrolled timing; it does not close the behavioral or end-to-end deployment gap.

The accelerated-teacher follow-up substantially reduces the headline generation ratio: FTE is 83–88 times faster than DDIM25, compared with 373–395 times against DDPM100. A trained distribution-distillation policy could define another frontier and is not reproduced here. The R3M supplement uses a globally pooled readout. The new same-graph trained-versus-untrained comparison addresses complete inherited visual weights within one graph, but does not compare task-specific and generic pretraining under a shared spatial readout. The observed recipe advantage should not be presented as an exhaustive comparison of modern robot representations or generative policy families.

## Conclusion

Task-trained visual conditioning supports compact deterministic control in the tested simulator, while leaving substantial behavioral capability behind. FTE's 50% and 41% retained-state success and its same-graph visual-weight contrasts support conditional attribution to inherited complete visual weights. Parameter and synchronized generation savings coexist with a 24–33-point deficit relative to DDIM25. The separately trained ACT endpoints constrain this recipe-level tradeoff without establishing multiplicity-adjusted FTE superiority. A separate four-seed analysis shows that a longer diffusion training recipe improves low success, although duration and schedule remain confounded and most failures still miss the positional tolerance. Finally, better correction-label fitting and selected-state recovery do not establish full-reset transfer. The combined evidence supports a measured capability–cost analysis and specific failure constraints, rather than a validated new generalization method.

## Reproducibility and Disclosure

The anonymous numerical archive preserves the historical 1,300 outcomes and 11 timing records, adds 200 ACT outcomes and four separate fresh-process serving records, and retains the prediction data for 52 corrective labels. A fifth standalone numerical script recomputes the six ACT contrasts from outcome CSVs and preserves the original four scripts and family definitions. The complete ACT raw traces were separately checked for first-hit success, physical-state fingerprints, executed H6 lanes and camera receipts. Logical training curves and actual repeated/uncertain compute are recorded separately. All five numerical recalculation scripts were executed successfully on a separate verification copy, as recorded in the accompanying execution receipt. The original four outputs remain byte-identical to the verified historical archive; the fifth independently recomputes the six ACT contrasts and four fresh-process profile quantiles from the supplied numerical records. The original eight-policy cohort was separately audited against 800 saved NPZ trajectory units; the anonymous archive does not contain complete trajectory NPZ files for all 1,300 evaluations. Of the 15 historical paired contrasts, 13 belong to four separately Holm-adjusted families, while two FTE–DDPM100 reference contrasts are unadjusted. The 36 selected continuations, 120 prospective residual-edit episodes, and three common-cut branches retain separate denominators and supplied source arrays. These materials support numerical reproduction within their documented scope rather than a complete training or simulator rerun. Not all serving images were archived, and historical teacher pretraining data and cost remain unavailable. All additional demonstrations and closed-loop evaluations reported here were simulated; the standalone comparison only reuses saved observations and adds no closed-loop rollouts. Author identities, funding, conflicts, and release permissions remain factual author responsibilities.

## Revision-specific diagnostic evidence.

The separate diffusion archive supplies 1,184 valid outcome summaries, all eight learning-curve summaries and a standalone numerical recalculation script. The source audit had additionally checked all 1,200 trace identities, including the 16 excluded initial-success records. The supplied outcome summaries do not constitute a redistribution of all original trajectories. The diagnostic supplement identifies reused root clusters, negative temporal studies and incomplete newer experiments. Its spatial results do not add independent retained-state observations. Neither the incomplete ACT dose matrix nor unfinished SmolVLA or pi0 adaptation is included as a completed model baseline. These omissions preserve missing evidence rather than assigning an unsupported zero score.

## Acknowledgment and AI Disclosure

OpenAI Codex assisted with research planning, experiment and audit code, drafting and revising the manuscript, supplement and captions, programmatic figure generation, and primary-source reference checks. The assistance extended beyond grammar editing. ChatGPT provided archived citation and author-side scientific reviews. A Google Gemini editorial draft informed structural revision; its proposed claims were checked against the preserved evidence rather than adopted automatically. Human-author verification and the final factual declarations remain required before submission.

## References

[1] C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. C. M. Burchfiel, and S. Song, “Diffusion Policy: Visuomotor policy learning via action diffusion,” in Robotics: Science and Systems, 2023, doi: 10.15607/RSS.2023.XIX.026.

[2] S. Nair, A. Rajeswaran, V. Kumar, C. Finn, and A. Gupta, “R3M: A universal visual representation for robot manipulation,” in CoRL, PMLR 205, pp. 892–909, 2023.

[3] C. Chi et al., “Diffusion policy: Visuomotor policy learning via action diffusion,” Int. J. Robot. Res., vol. 44, no. 10–11, pp. 1684–1704, 2025, doi: 10.1177/02783649241273668.

[4] Y. Li, N. Darwiche, A. Razmjoo, S. Liu, Y. Du, A. Ijspeert, and S. Calinon, “Geometry-aware policy imitation,” arXiv:2510.08787, 2025. Institutional 2026 manuscript, Appendix C.3. Available: https://publications.idiap.ch/attachments/papers/2026/Li_ICLR_2026.pdf.

[5] Y. Deng, Y. Jin, X. Jia, J. Xue, G. Neumann, and G. Chalvatzaki, “Robot-DIFT: Correspondence-sensitive diffusion features for contact-rich robot manipulation,” arXiv:2602.11934v2, 2026. Available: https://arxiv.org/abs/2602.11934v2.

[6] J. Song, C. Meng, and S. Ermon, “Denoising diffusion implicit models,” in ICLR, 2021.

[7] A. Prasad, K. Lin, J. Wu, L. Zhou, and J. Bohg, “Consistency Policy: Accelerated visuomotor policies via consistency distillation,” in Robotics: Science and Systems, 2024, doi: 10.15607/RSS.2024.XX.071.

[8] Z. Wang et al., “One-step diffusion policy: Fast visuomotor policies via diffusion distillation,” in ICML, PMLR 267, pp. 63399–63416, 2025.

[9] Q. Zhao et al., “Hybrid consistency policy: Decoupling multi-modal diversity and real-time efficiency in robotic manipulation,” IEEE Robot. Autom. Lett., vol. 11, no. 7, pp. 8825–8832, 2026, doi: 10.1109/LRA.2026.3701559.

[10] Y. Wu, H. Wang, Z. Chen, J. Pang, and D. Xu, “On-device diffusion transformer policy for efficient robot manipulation,” in ICCV, pp. 14073–14083, 2025.

[11] J. Zhou, S. Lin, S. Fu, Z. Li, G. Zhou, and Q. Wu, “Freeze, Share, Shrink: Rethinking the action backbone in diffusion policies,” arXiv:2511.12101v3, 2026.

[12] T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, “Learning fine-grained bimanual manipulation with low-cost hardware,” in Robotics: Science and Systems, 2023, doi: 10.15607/RSS.2023.XIX.016.

[13] S. Ross, G. Gordon, and D. Bagnell, “A reduction of imitation learning and structured prediction to no-regret online learning,” in AISTATS, PMLR 15, pp. 627–635, 2011.

[14] J. Pari, N. M. Shafiullah, S. P. Arunachalam, and L. Pinto, “The surprising effectiveness of representation learning for visual imitation,” in Robotics: Science and Systems, 2022, doi: 10.15607/RSS.2022.XVIII.010.

[15] Y. Wu and K. He, “Group normalization,” in ECCV, pp. 3–19, 2018, arXiv:1803.08494.

[16] S. Levine, C. Finn, T. Darrell, and P. Abbeel, “End-to-end training of deep visuomotor policies,” J. Mach. Learn. Res., vol. 17, no. 39, pp. 1–40, 2016.

[17] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in CVPR, pp. 770–778, 2016.

[18] J. Deng et al., “ImageNet: A large-scale hierarchical image database,” in CVPR, 2009, doi: 10.1109/CVPR.2009.5206848.
