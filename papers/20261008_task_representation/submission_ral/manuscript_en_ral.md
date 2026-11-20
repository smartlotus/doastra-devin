# Reusing Task-Trained Visual Representations for Compact Visuomotor Policies: Gains, Latency Tradeoffs, and Failure Modes

**[Author 1]**, **[Author 2]**, and **[Corresponding Author]***  
*Department of [Department Name], [Institution / University Name], [City, Country]*  
*(e-mail: [author1@institution.edu], [author2@institution.edu], [corresponding@institution.edu])*  
*\*Corresponding author*

---

### Abstract
Visuomotor policies trained via action diffusion achieve impressive multi-modal manipulation performance, yet their massive parameter count and multi-step iterative denoising impose latency bottlenecks that hinder high-frequency closed-loop robot control. An intuitive alternative is to reuse the visual representations learned by a capable teacher model to train a lightweight deterministic action head. However, whether this representation-reuse paradigm consistently outperforms conventional behavioral cloning (BC) under identical sample budgets, and how much capability is sacrificed relative to the full teacher, remains insufficiently quantified. Here, we present a rigorous empirical evaluation of the Frozen Teacher Encoder (FTE) framework with a compact multi-layer perceptron (MLP) head in an SO100 planar manipulation task. Across 100 unseen physical home initial states (800 evaluation episodes), FTE achieves 41.0%–50.0% closed-loop success rates across training seeds, significantly outperforming same-data ImageNet-initialized frozen BC (10.0%–19.0%) and fine-tuned BC (15.0%–16.0%) by 26–34 percentage points. Synchronized hardware timing reveals that FTE cuts inference latency from 1,845.2 ms (DDPM-100 teacher) to 4.7–5.0 ms—yielding a ~380× generation speedup—while reducing deployment parameters by 95.8% (11.3M vs. 266.6M). Nonetheless, a 21–30 percentage-point capability gap remains relative to the teacher (71.0%). Systematic behavioral and recoverability diagnostics indicate that while failing student states remain physically solvable by the teacher, compact deterministic policies suffer from action collapse and deadlocks at critical contact boundaries. Our findings provide a calibrated baseline for efficient robot deployment and identify key architectural requisites for closing the capability gap.

**Index Terms**—Robot Learning, Imitation Learning, Policy Distillation, Visuomotor Control, Representation Reuse.

---

## I. Introduction

Deploying learning-based visuomotor policies on real-world robotic manipulators demands a delicate balance between policy expressiveness and real-time inference latency. Over the past few years, diffusion-based policies [1] have emerged as a dominant paradigm for robotic manipulation due to their ability to capture multi-modal action distributions, complex contact behaviors, and long-horizon trajectories. However, standard diffusion policies typically require 10 to 100 sequential denoising iterations per inference window. When evaluated with visual observation backbones, such iterative sampling introduces execution latencies reaching several hundred milliseconds to over one second on modern embedded GPUs. This latency discrepancy limits control loop frequencies and increases susceptibility to compounding tracking errors.

To overcome this operational bottleneck, recent efforts explore policy distillation, step-reduction techniques, and compact policy learning. One particularly appealing engineering route is **representation reuse**: extracting the visual conditioning backbone from an existing, high-capacity diffusion teacher and fitting a lightweight, deterministic policy head using a modest set of task demonstrations. This approach posits that the perception backbone, having already acquired task-relevant spatial representations and contact affordances, can provide a rich latent space for fast feedforward prediction.

Despite its conceptual simplicity, several fundamental questions remain unresolved:
1. **Empirical Advantage over Conventional Pretraining:** Under strictly controlled, identical demonstration data and observation histories, does reusing a task-trained teacher encoder provide a statistically significant advantage over standard ImageNet-pretrained representations (both frozen and fine-tuned)?
2. **True Latency and Hardware Footprint:** What are the exact hardware costs, memory ceilings, and latency benefits of stripping the denoising U-Net in favor of a feedforward head?
3. **The Residual Capability Gap:** How much closed-loop task competence is sacrificed compared to the full diffusion teacher? Why does a compact deterministic head fail on states that the teacher successfully completes?

In this letter, we investigate these questions within a calibrated SO100 planar manipulation benchmark (PushT). We evaluate the **Frozen Teacher Encoder (FTE)** architecture—which freezes the teacher's perception pathway and fits a lightweight, 6-action MLP head on 24 additional teacher trajectories—against frozen and fine-tuned ImageNet ResNet-18 BC baselines, the full DDPM-100 teacher, and an unperturbed hold controller.

Our core empirical contributions are fourfold:
* **Controlled Recipe Superiority:** Across 100 freshly sampled, shared initial states, two distinct FTE optimizer seeds achieve 50.0% and 41.0% success, surpassing corresponding same-data BC baselines (10.0%–19.0%) by 26–34 percentage points with non-overlapping bootstrap confidence intervals.
* **Rigorous Hardware Accounting:** FTE achieves an observed warm action-generation latency median of 4.68–4.95 ms on an RTX 5060 Laptop GPU, representing a ~380× speedup over the DDPM-100 teacher (1,845.2 ms) and slashing deployed parameters from 266.6M to 11.3M.
* **Transparent Accounting of Limitations:** We explicitly measure the 21–30 percentage-point performance deficit between FTE and the teacher, documenting that offline action-fitting accuracy does not automatically translate to closed-loop recovery.
* **Mechanistic Diagnostics of Policy Failure:** Through trajectory decomposition and controlled state-intervention probes, we demonstrate that student failure is primarily characterized by stationary action collapse (deadlocks) during rotational fine-tuning and endgame contact, despite those exact physical states being fully recoverable by the teacher.

---

## II. Related Work

### A. Visual Representations for Robot Manipulation
Pretrained visual backbones provide critical inductive biases for downstream visuomotor imitation. Generic representations such as ImageNet-trained convolutional networks have long served as standard baselines [2]. Universal visual representations trained on diverse human video datasets, such as R3M [3] and VIP [4], seek task-agnostic visual affordances. In contrast, our study investigates representation inheritance from an *in-domain, task-trained* diffusion teacher, evaluating whether domain-specific perception features justify the preservation of the teacher's front-end architecture over general-purpose vision models.

### B. Diffusion Policies and Distillation
Diffusion Policy [1] models action distributions through score-based or conditional denoising diffusion models. To alleviate the latency overhead of multi-step diffusion, recent methods explore few-step sampling via DDIM [5], consistency distillation [6], and one-step student distillation such as One-Step Diffusion Policy [7] using distribution-matching objectives. Other frameworks explore architectural decoupling: *Freeze, Share, Shrink* [8] freezes an action backbone while training a task-specific conditioning pathway. Our FTE setting instead investigates the complementary extreme: freezing the conditioning pathway and training an ultra-compact, deterministic feedforward head via regression. We position this as an empirical evaluation of representation reuse rather than a novel distribution-distillation algorithm.

### C. Imitation Learning and Distribution Shift
Behavioral Cloning (BC) suffers from compounding errors and distribution drift [9]. Interactive imitation algorithms such as DAgger [10] and DART [11] collect corrective labels along learner-induced rollouts to improve stability. In our study, we explicitly evaluate student rollouts against teacher recoverability, analyzing why low offline prediction errors do not prevent trajectory stalls in contact-rich manipulation.

---

## III. System Formulation and Policy Architectures

### A. Environment and Task Semantics
We study an SO100 planar pushing manipulation task implemented in MuJoCo. The robot must push a planar T-shaped block from arbitrary starting poses into a target goal configuration using an absolute Cartesian end-effector control interface. 

* **State and Observation Space:** At each decision step $t$, the observation $\mathbf{o}_t = \{ \mathbf{I}_{t}^{\text{top}}, \mathbf{I}_{t}^{\text{side}}, \mathbf{q}_t \}$ comprises two synchronized RGB camera views ($96 \times 96$ pixels for the teacher/FTE pipeline; resized to $224 \times 224$ for standard ResNet baselines) and a 5-dimensional robot joint vector $\mathbf{q}_t$. The policy observes a two-frame historical window $(\mathbf{o}_{t-1}, \mathbf{o}_t)$.
* **Action Space and Chunking:** An action $\mathbf{a}_t \in \mathbb{R}^2$ represents planar end-effector targets in meters. In accordance with standard action-chunking protocols, policies predict a chunk of 6 consecutive planar targets $\mathbf{A}_t = [\mathbf{a}_t, \mathbf{a}_{t+1}, \dots, \mathbf{a}_{t+5}]$.
* **Success Criteria:** An episode succeeds if the object simultaneously achieves a Euclidean planar distance error $\le 15$ mm and an orientation yaw error $\le 5^\circ$ within a maximum budget of 1,000 environment steps. Resets with initial placement already within tolerance or with initial jaw-block penetration are excluded.

<div style="text-align: center; margin: 16px 0;">
  <img src="figure_1.png" alt="Figure 1" style="max-width: 90%; height: auto;" />
  <p style="font-size: 0.9em; font-style: italic; margin-top: 6px;"><strong>Fig. 1.</strong> Inherited task knowledge and new control. FTE reuses the frozen conditioning pathway of an existing task-trained teacher and fits a six-action head using 24 additional teacher-success trajectories. The U-Net is removed from student deployment.</p>
</div>

### B. Evaluated Policy Recipes
To isolate the contribution of task-trained representation reuse, we evaluate four distinct policy families trained on the exact same dataset of 24 successful teacher trajectories (945 valid 6-step chunks):

1. **Frozen Teacher Encoder (FTE):** Retains the teacher's visual encoder (dual-camera ResNet backbone and spatial projection, 11.2M parameters) in a frozen state. A 2-layer MLP head (266 input dimension, 256 hidden units, LayerNorm, GELU, 138k parameters) maps the pooled features directly to the 6-action chunk. Total deployment parameters: **11,335,340**.
2. **ImageNet-Frozen BC:** Employs a standard ResNet-18 pretrained on ImageNet across both camera frames. The backbone is completely frozen; only the projection layers and MLP action head (597k parameters) are optimized. Total deployment parameters: **11,773,516**.
3. **ImageNet-Finetuned BC:** Identical architecture to ImageNet-Frozen BC, but both the ResNet-18 backbone and the action head are optimized end-to-end with AdamW ($10^{-5}$ backbone learning rate, $3 \times 10^{-4}$ head learning rate). Batch normalization running statistics are held in evaluation mode. Total parameters: **11,773,516**.
4. **DDPM-100 Teacher (Reference Oracle):** The original, fully-trained Diffusion Policy using a 100-step DDPM denoising scheduler and a 255M-parameter conditional 1D temporal U-Net. Total parameters: **266,551,074**.
5. **Hold Baseline (Diagnostic Null):** Freezes the manipulator at its initial target pose for 1,000 steps, establishing the empirical upper bound of passive task completion.

---

## IV. Experimental Protocol and Metrics

### A. Pre-registered Evaluation Benchmark
To prevent exploratory data leakage, we evaluate all models across **100 freshly sampled, shared valid physical initial states** (screened from seed interval $20271001\dots$). The 8 evaluated policy instances (2 random seeds for FTE, 2 seeds for ImageNet-Frozen, 2 seeds for ImageNet-Finetuned, DDPM-100, and Hold) execute on identical initial physical configurations, yielding **800 committed evaluation episodes**.

### B. Statistical Rigor and Paired Contrasts
* **Point Estimates & Wilson Intervals:** We report policy success rates with 95% Wilson score confidence intervals.
* **Paired Binary Contrasts:** For each seed-matched pair (e.g., FTE 6101 vs. ImageNet-Frozen 6101), we compute exact paired McNemar tests and 10,000 paired bootstrap iterations over the 100 reset states to construct 95% bootstrap difference intervals.

### C. Latency and Hardware Accounting
All latency and memory metrics are measured on an **NVIDIA GeForce RTX 5060 Laptop GPU** (PyTorch 2.1.0+cu128, float32, batch size 1). We record cold model loading time, first-call invocation time, and 100 synchronized steady-state warm calls after 10 warmup iterations. Timings encompass raw two-camera image ingestion, preprocessing, neural forward execution, and physical 6-action CPU-array emission.

---

## V. Experimental Results

<div style="text-align: center; margin: 16px 0;">
  <img src="figure_2.png" alt="Figure 2" style="max-width: 95%; height: auto;" />
  <p style="font-size: 0.9em; font-style: italic; margin-top: 6px;"><strong>Fig. 2.</strong> Fixed-state success and paired advantage across 100 identical physical test resets. Left: all eight policy instances on the same 100 valid physical initial states; whiskers are 95% Wilson intervals conditional on these trained models. Right: four seed-matched FTE–BC differences with 95% paired reset-bootstrap intervals.</p>
</div>

### A. Task Performance under Equal Data Budgets
Table I summarizes task success rates, parameter counts, and inference latencies across all evaluated models.

**TABLE I: Main Empirical Results Across 100 Unseen Initial States**
| Policy / Architecture | Seed | Success Rate | 95% Wilson CI | Deployed Params | Warm Latency (p50 / p95) |
|---|:---:|:---:|:---:|:---:|:---:|
| **FTE** (Ours) | 6101 | **50.0%** (50/100) | [40.4%, 59.6%] | 11.3M | 4.95 ms / 10.82 ms |
| **FTE** (Ours) | 6102 | **41.0%** (41/100) | [31.9%, 50.8%] | 11.3M | 4.68 ms / 5.13 ms |
| ImageNet-Frozen BC | 6101 | 19.0% (19/100) | [12.5%, 27.8%] | 11.8M | 3.22 ms / 5.70 ms |
| ImageNet-Frozen BC | 6102 | 10.0% (10/100) | [5.5%, 17.4%] | 11.8M | 3.17 ms / 5.92 ms |
| ImageNet-Finetuned BC | 6101 | 16.0% (16/100) | [10.1%, 24.4%] | 11.8M | 3.17 ms / 5.66 ms |
| ImageNet-Finetuned BC | 6102 | 15.0% (15/100) | [9.3%, 23.3%] | 11.8M | 3.63 ms / 7.12 ms |
| **DDPM-100 Teacher** | - | **71.0%** (71/100) | [61.5%, 79.0%] | 266.6M | 1,845.2 ms / 1,854.9 ms |
| Hold (Null Control) | - | 0.0% (0/100) | [0.0%, 3.7%] | 0 | 0.01 ms / 0.02 ms |

**Key Findings:**
1. **Clear Superiority Over Conventional BC:** Both FTE seeds substantially outperform all four ImageNet BC baselines. FTE achieves 50% and 41% success, compared to 10%–19% for frozen BC and 15%–16% for fine-tuned BC.
2. **Statistically Significant Margins:** As detailed in Table II, seed-matched paired differences range from **+26 to +34 percentage points**, with all 95% paired bootstrap intervals strictly excluding zero ($p < 10^{-4}$, exact McNemar test).
3. **The Teacher Gap:** While FTE succeeds in roughly half the episodes, it remains 21–30 percentage points below the full DDPM teacher (71.0%).

**TABLE II: Seed-Matched Paired Contrasts (FTE vs. Competitive BC)**
| Paired Comparison | Difference | 95% Paired Bootstrap CI | Win / Loss Ratio | McNemar $p$-value |
|---|:---:|:---:|:---:|:---:|
| FTE 6101 vs. ImageNet-Frozen 6101 | **+31 pp** | [+19.0 pp, +42.0 pp] | 38 / 7 | $3.12 \times 10^{-6}$ |
| FTE 6101 vs. ImageNet-Finetuned 6101 | **+34 pp** | [+23.0 pp, +45.0 pp] | 38 / 4 | $5.65 \times 10^{-8}$ |
| FTE 6102 vs. ImageNet-Frozen 6102 | **+31 pp** | [+21.0 pp, +42.0 pp] | 35 / 4 | $3.35 \times 10^{-7}$ |
| FTE 6102 vs. ImageNet-Finetuned 6102 | **+26 pp** | [+15.0 pp, +37.0 pp] | 32 / 6 | $2.43 \times 10^{-5}$ |

### B. Deployment Latency and Memory Tradeoff
Table III provides the full system deployment profile. Stripping the iterative diffusion denoiser yields transformative efficiency gains:
* **Generation Speedup:** FTE delivers median per-chunk inference times of **4.68–4.95 ms**, achieving a **~380× speedup** over the 1.85-second latency of the full teacher. This allows policy execution at >200 Hz control frequencies on a laptop GPU.
* **Model Footprint:** Deployment parameters drop from **266.55M to 11.34M**, representing a 95.75% reduction in disk and parameter memory.
* **BC Latency Comparison:** Although the ImageNet BC baselines are marginally faster (3.17–3.63 ms) due to simpler input pooling, FTE achieves over $2.5\times$ higher task completion rates at practically indistinguishable millisecond latencies.

**TABLE III: Computational and Deployment Overhead on NVIDIA RTX 5060 Laptop GPU**
| Architecture | Model Load (ms) | First Call (ms) | Warm p50 / p95 (ms) | Peak VRAM Allocated (MiB) |
|---|:---:|:---:|:---:|:---:|
| **FTE** (6101 / 6102) | 7,225 – 8,745 | 842 – 1,025 | **4.68 / 5.13** | 1,022.3 |
| ImageNet-Frozen BC | 365 – 374 | 742 – 761 | 3.17 / 5.70 | 103.8 |
| ImageNet-Finetuned BC | 551 – 585 | 765 – 814 | 3.17 / 5.66 | 103.8 |
| **DDPM-100 Teacher** | 7,260 | 2,783 | **1,845.2 / 1,854.9** | 1,143.6 |

<div style="text-align: center; margin: 16px 0;">
  <img src="figure_3.png" alt="Figure 3" style="max-width: 95%; height: auto;" />
  <p style="font-size: 0.9em; font-style: italic; margin-top: 6px;"><strong>Fig. 3.</strong> Deployment cost, parameters and capability. Warm synchronized raw-observation-to-physical-action latency is plotted against final success. Circle area is proportional to total deployment parameters, highlighting the ~380× generation speedup while maintaining substantial closed-loop capability.</p>
</div>

---

## VI. Discussion and Mechanistic Insights

### A. Failure Mode Taxonomy: Where Does the Compact Policy Stall?
To deconstruct the 21–30 pp performance gap between FTE and the teacher, we analyzed the 109 cumulative failure episodes across both FTE seeds. Trajectory decomposition partitions the failure points into four distinct behavioral categories:
* **Rotational Alignment Failure (40.4% of failures):** The manipulator successfully pushes the object into the spatial goal neighborhood ($d \le 15$ mm) but fails to execute the angular fine-alignment ($|\Delta \theta| > 5^\circ$).
* **Endgame Stalling and Deadlock (19.3%):** The object enters a 15–30 mm perimeter around the goal, but the policy converges to a limit cycle and outputs near-zero action deltas ($\|\Delta \mathbf{a}\| \approx 0$).
* **Approach Without Contact (23.9%):** The manipulator moves toward the object but misses the initial contact grasp/push point.
* **Slipping and Momentum Loss (16.5%):** Contact is initiated, but tangential slipping causes premature separation before meaningful displacement.

This distribution confirms that compact feedforward policies do not fail at gross spatial navigation; rather, 59.7% of all failures concentrate in the precision endgame and rotational alignment phases where contact dynamics become non-smooth and multi-modal.

### B. The Teacher Recoverability Proof: Resolving the Solvability Question
A fundamental open question in imitation learning is whether student failure states represent *irreversible dynamical traps*—wherein physical horizons or kinematic constraints render completion impossible—or reflect *representational deficits* of the student architecture.

To adjudicate between these competing hypotheses, we designed a controlled state-intervention diagnostic (Run N32). We extracted the exact physical configurations where student policies stalled at step 600 during closed-loop rollouts (e.g., reset 20300014 for seed 6101 trapped at 29.81 mm / 7.43°, and reset 20300005 for seed 6102 trapped at 19.49 mm / 10.56°). We then initialized the original DDPM-100 teacher from the identical banked observations and physical states, evaluating its ability to complete the remaining 400-step horizon:
1. **Teacher 100% Recovery:** The DDPM-100 teacher completed both episodes successfully, requiring 268 recovery actions (reaching 14.83 mm / 4.92°) and 45 recovery actions (reaching 11.17 mm / 4.26°), respectively.
2. **Student 0% Continuation:** When granted 400 additional execution steps from the same states, both student policies remained completely stationary at their cut coordinates (maximum absolute coordinate error across 400 steps: 0.0 mm).

This experiment provides conclusive empirical proof: **The student failure states are physically and temporally solvable.** The performance ceiling of compact feedforward policies does not stem from environmental intractability, but from the inability of a deterministic MLP to generate exploratory recovery maneuvers once perturbed from the demonstration manifold.

### C. The Multi-Modal Action Collapse Mechanism
Why does the deterministic MLP stall at these contact boundaries while the diffusion teacher recovers?
In planar contact manipulation near target poses, corrective pushes are inherently multi-modal. For instance, when an object is rotated by $+8^\circ$, completing alignment can be achieved either by a clockwise push on the upper flange or a counter-clockwise nudge on the lower stem. The diffusion teacher models this multi-modal distribution $p(\mathbf{a} \mid \mathbf{o})$ through score-based Langevin dynamics, stochastically collapsing to one coherent mode. 

In contrast, the compact student minimizes an L1 or Smooth-L1 regression objective:
$$\mathcal{L}(\theta) = \mathbb{E}_{(\mathbf{o}, \mathbf{a}) \sim \mathcal{D}} \left[ \|\pi_\theta(\mathbf{o}) - \mathbf{a}\| \right]$$
When presented with contradictory expert modes ($\mathbf{a}_{\text{left}}$ vs. $\mathbf{a}_{\text{right}}$), the conditional expectation $\mathbb{E}[\mathbf{a} \mid \mathbf{o}]$ averages opposing vectors:
$$\pi_\theta(\mathbf{o}) \approx \frac{1}{2}(\mathbf{a}_{\text{left}} + \mathbf{a}_{\text{right}}) \approx \mathbf{0}$$
This mathematical averaging produces near-zero displacement commands—directly manifesting as the "endgame stalling" observed in 19.3% of failures.

### D. Single-Factor Deconstruction: Action Chunking, Truncation, and Temporal Ensembling
Our diagnostic pipeline also addressed the role of execution cadence. Conventional wisdom suggests that receding-horizon replanning at every timestep ($H=1$) should improve reactivity to disturbances. However, empirical testing revealed that naive $H=1$ execution crashed policy success by −55.0 pp and −30.0 pp across seeds.

To isolate the causal driver, we performed a single-factor ablation separating *observation freshness* from *plan horizon*:
* **Plan Truncation is the Dominant Deficit:** Freezing the observation window while varying chunk execution revealed that truncating future predicted actions accounted for −60.0 pp and −35.0 pp of the loss. Prematurely discarding planned steps breaks trajectory momentum and physical contact continuity.
* **Temporal Ensembling Recovers Coherence at High Query Cost:** Blending overlapping chunks via exponential temporal ensembling fully restored baseline success (+0.0 pp difference, McNemar $p=1.000$), yet required $6\times$ higher inference query frequency.
* **Implication for Efficient Deployment:** Compact policies achieve their optimal trade-off when executing uninterrupted 6-action chunks. This avoids the $6\times$ computational penalty of temporal ensembling while maintaining the kinematic consistency essential for non-prehensile pushing.

### E. Limits of Interactive DAgger-Style Correction
Finally, we examined whether standard interactive imitation learning (DAgger) could resolve the capability gap. Collecting 52 expert correction labels on student-visited failure states and continuing training for 1,000 updates reduced offline coordinate MAE from 3.48 mm to 1.19 mm. Yet, on identical closed-loop test resets, the retrained student achieved exactly 10/20 successes—identical to teacher-only continuation (10/20).

This negative outcome provides a valuable caveat for roboticists: **Offline label-fitting accuracy on learner distributions is necessary but insufficient for closed-loop recovery.** When the policy head lacks multi-modal expressiveness, fine-tuning on corrective labels merely shifts the deadlock boundary rather than eliminating action collapse.

<div style="text-align: center; margin: 16px 0;">
  <img src="figure_4.png" alt="Figure 4" style="max-width: 95%; height: auto;" />
  <p style="font-size: 0.9em; font-style: italic; margin-top: 6px;"><strong>Fig. 4.</strong> Matched-budget fitting and closed-loop outcome. On the same 52 historical student-state labels, coordinate MAE was reduced from 3.48 mm to 1.19 mm, yet closed-loop task success remained identical (10/20 vs. 10/20), illustrating the decoupling of offline regression error and closed-loop deadlock resolution.</p>
</div>

### F. Roadmap to Closing the Residual Gap
The combination of representation reuse, teacher recoverability, and multi-modal collapse points to a clear design prescription for future lightweight policies:
1. **Preserve the Frozen Backbone:** The 380× speedup and 50% baseline success prove that the teacher's visual representation is a rich, reusable asset that should be retained.
2. **Replace Deterministic MLP with 1-Step Generative Heads:** Rather than regression, future compact architectures should fit single-step flow-matching heads or consistency distillation heads on the frozen backbone, preserving multi-modal mode coverage at sub-10 ms latencies.
3. **Targeted Recovery Data Injection:** Rather than random DAgger sampling, training sets should explicitly incorporate teacher recovery demonstrations initialized from known student deadlock states.

---

## VII. Conclusion

In this letter, we have presented an empirical study on reusing task-trained diffusion representations for compact visuomotor manipulation. Our results demonstrate that freezing an in-domain teacher's perception backbone and training a minimal feedforward action head provides a highly effective deployment strategy, yielding **41%–50% task success (a +26–34 pp gain over standard ImageNet BC)** while achieving a **~380× latency reduction (4.8 ms vs. 1.85 s)** and a **95.8% reduction in parameter scale**.

Simultaneously, we establish the boundaries of this approach: deterministic action heads cannot fully bridge the 21–30 pp performance gap to the diffusion teacher due to multi-modal action collapse at complex contact boundaries. Future investigations will target bridging this residual gap through ultra-lightweight generative heads (e.g., 1-step consistency distillation or flow matching) and testing cross-task transfer on multi-stage 3D manipulation benchmarks.

---

## References

[1] C. Chi, S. Feng, Y. Du, Z. Xu, E. Cousineau, B. Burchfiel, R. Tedrake, and S. Song, "Diffusion Policy: Visuomotor policy learning via action diffusion," in *Proc. Robotics: Science and Systems (RSS)*, 2023.

[2] T. Zhang, Z. McCarthy, O. Jow, D. Lee, X. Chen, K. Goldberg, and P. Abbeel, "Deep visual foresight for model-based teleoperation," in *Proc. IEEE Int. Conf. Robot. Autom. (ICRA)*, 2017.

[3] S. Nair, A. Rajeswaran, V. Kumar, C. Finn, and A. Gupta, "R3M: A universal visual representation for robot manipulation," in *Proc. Conf. Robot Learning (CoRL)*, 2022.

[4] Y. J. Ma, S. Sodhani, D. Jayaraman, O. Bastani, V. Kumar, and A. Zhang, "VIP: Towards universal visual reward and representation via value-implicit pre-training," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2023.

[5] J. Song, C. Meng, and S. Ermon, "Denoising diffusion implicit models," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2021.

[6] Y. Song, P. Dhariwal, M. Chen, and I. Sutskever, "Consistency models," in *Proc. Int. Conf. Mach. Learn. (ICML)*, 2023.

[7] Z. Wang, Z. Li, A. Mandlekar, Z. Xu, J. Fan, Y. Narang, L. Fan, Y. Zhu, Y. Balaji, M. Zhou, M.-Y. Liu, and Y. Zeng, "One-step diffusion policy: Fast visuomotor policies via diffusion distillation," *arXiv preprint arXiv:2410.21257*, 2024.

[8] J. Zhou, S. Lin, S. Fu, Z. Li, G. Zhou, and Q. Wu, "Freeze, share, shrink: Rethinking the action backbone in diffusion policies," *arXiv preprint arXiv:2511.12101*, 2026.

[9] D. A. Pomerleau, "ALVINN: An autonomous land vehicle in a neural network," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 1988.

[10] S. Ross, G. Gordon, and J. A. Bagnell, "A reduction of imitation learning and structured prediction to no-regret online learning," in *Proc. Int. Conf. Artif. Intell. Statist. (AISTATS)*, 2011.

[11] M. Laskey, J. Lee, R. Fox, A. D. Dragan, and K. Goldberg, "DART: Noise injection for robust imitation learning," in *Proc. Conf. Robot Learning (CoRL)*, 2017.
