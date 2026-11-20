# Spatial and training-recipe sensitivity of visuomotor imitation

**Authors and affiliations:** Author names, affiliations and corresponding-author details must be supplied by the authors.

**Summary**

**Visuomotor imitation policies can reproduce demonstrated behaviour, but success at a reference configuration does not establish performance across a workspace. Action-chunking and diffusion-based policies provide powerful sequence models,<sup>1,2</sup> yet comparisons also depend on demonstration allocation, execution settings and training recipes. Here we examine these dependencies in simulated robotic pushing through local policy confirmation, a completed replicated demonstration-allocation study and a separate diffusion-recipe experiment. Local translations expose differences between fixed policy instances. Across nine trained students, equal-count spatially balanced demonstrations do not consistently outperform random allocation, and the preferred execution setting varies between checkpoints. On a fixed demonstration pool, a longer diffusion training recipe improves all four new optimizer-seed point estimates, while absolute task success remains low. These results support conditional, protocol-specific interpretations of performance rather than architecture-wide rankings or a generalization boundary. They also identify the controls needed to separate spatial coverage from basic task learning in subsequent interventions.**

## Main text

Learning robot behaviour from demonstrations replaces hand-designed action rules with predictions conditioned on observations. Action Chunking with Transformers (ACT) models action sequences,<sup>1</sup> whereas Diffusion Policy generates actions through conditional denoising.<sup>2</sup> Both make the relation between observations and future actions a central modelling choice. Closed-loop evaluation remains necessary because a policy's own actions influence the observations it subsequently receives, a dependence that distinguishes imitation learning from independent supervised prediction.<sup>3</sup> Low action-prediction error therefore need not imply reliable task completion.

Spatial displacement provides a concrete way to probe that distinction. Moving an object changes its appearance and its relationship to the robot; moving a target changes the required manipulation; moving both preserves their relative translation but changes their relationship to the fixed robot and cameras. These interventions need not produce similar outcomes. A policy comparison at one nominal configuration cannot establish its ordering at displaced configurations, and a sparse set of successful positions cannot certify a continuous region of reliable operation.

Demonstration coverage is an intuitive response to positional failure. Under a fixed demonstration count, however, allocating trajectories across more positions also changes the examples available at each position. The resulting comparison depends on the particular trajectories, optimizer initialization, training recipe and execution convention. A consistent benefit of a balanced allocation must consequently be demonstrated rather than inferred from the geometry of the sampling rule. Similarly, low performance from one trained diffusion model does not by itself identify an architectural limitation.

We address these questions using three completed studies within one simulated robotic-arm pushing system. First, a new-seed local confirmation compares existing policy instances at home and at two translated configurations. Second, a nine-student experiment compares home-only, random and balanced allocations at equal demonstration count, with each trained checkpoint evaluated under two execution settings. Third, four newly trained diffusion seed pairs test sensitivity to a coupled change in training duration and learning-rate schedule. The studies provide complementary evidence but do not form a single factorial experiment. Their data pools, checkpoint provenance and reset windows remain separate throughout the analysis.

### Local displacement changes policy-instance comparisons

The task is to push a T-shaped object to a target pose using a simulated robotic arm. Policies receive two RGB views and joint state and issue absolute planar control targets. Task success requires both positional and angular tolerances; initially successful resets are retained but excluded from the valid denominator. Goal-only and joint object–goal translations are evaluated with the robot and cameras fixed. The joint transformation preserves the initial object-to-goal displacement, but it is not a symmetry of the complete manipulation system.

The local confirmation comprised 900 episodes: three policy configurations, three conditions and 100 shared reset seeds per condition. All 900 outcomes were valid. At home, ACT A0, ACT A2 and the historical diffusion checkpoint achieved 79/100, 74/100 and 83/100 successes, respectively. At target x +20 mm, their success counts were 22/100, 29/100 and 70/100; at joint x +20 mm, they were 13/100, 35/100 and 63/100 (Fig. 1). The displacement effects were therefore substantial for these policy instances, while the size of the cross-policy separation depended on the condition.

Three paired comparisons were specified in the local execution plan before this confirmation: A0 versus diffusion and A2 versus diffusion at target x +20 mm, and A2 versus diffusion at joint x +20 mm. Exact paired-binary tests<sup>4</sup> with Holm adjustment within this three-member family<sup>5</sup> supported differences of 48, 41 and 28 percentage points, respectively. The corresponding adjusted P values were 3.3024 × 10⁻¹¹, 5.4337 × 10⁻⁸ and 3.0695 × 10⁻⁴. These comparisons identify differences between fixed checkpoints under the specified conditions. Historical training sources were not harmonized, so they cannot attribute the differences to architecture alone.

The confirmation was prompted by an earlier exploratory scan and used separate reset seeds. We do not pool the scan with confirmation or extend the local tests to unmeasured positions. A preceding seven-condition confirmation had detected no adjusted paired differences and had not included target x +20 mm. Its result and the later local separation concern different condition sets. Together they illustrate why the positions selected for confirmation determine the scope of a policy comparison; a failure to detect a difference on one set is not an equivalence result for the workspace.

### Balanced demonstration allocation does not provide a uniform advantage

An automated simulation expert supplied new demonstrations without additional teleoperation. The expert used privileged state and simulation lookahead, whereas students used only images and joint state. Of 248 collection attempts, 243 met the specified quality gates. This qualification established trajectory integrity and task completion under the expert contract; it did not establish that visual students would reproduce the expert or that all policy-test resets were feasible.

The student experiment selected 20 demonstrations per model from one fixed 40-trajectory training pool. Home-only selected from the 24 home trajectories, random selected across the full pool, and balanced selected four trajectories at each of five target locations. Three optimizer and selection-seed settings per allocation produced nine ACT students. Every run completed 5,000 updates; evaluation used the checkpoint selected by the pre-existing validation rule, not necessarily the final update. Each selected checkpoint was evaluated at 13 goal locations under both execution settings, yielding 23,400 records and 23,112 valid outcomes after 288 initial-success exclusions.

Home-only achieved the largest descriptive home mean in both execution settings: 33.33% in A0 and 23.81% in A2. Balanced achieved 26.19% and 16.67%, respectively (Fig. 2). At the geometrically extrapolated ±30 mm locations, random and balanced were close: 10.96% versus 10.71% in A0, and 8.78% versus 8.61% in A2. These are means of condition-macro rates over three training runs, not confidence bounds or estimates from independent demonstration cohorts.

The run-level contrasts are essential to interpreting these averages. Balanced-minus-random extrapolation effects changed sign across runs in both modes. Balanced-minus-home-only also changed sign under A0; under A2, its extrapolation point differences were positive in all three runs. The latter is a limited directional observation rather than evidence of a population-level advantage. The experiment therefore does not support balanced coverage as a uniformly effective remedy, but it also does not establish that coverage is ineffective or that balanced and random allocations are equivalent.

Several design features constrain the explanation. All groups draw from the same candidate collection. Optimizer and demonstration-selection seeds vary together. Moreover, the balanced rule uses every available non-home trajectory, so its selection-seed variation does not resample those spatial cells. Shared normalization uses the full training candidate pool, and checkpoint validation includes all five supported target locations. Consequently, equal selected trajectory counts do not mean the pipelines access identical amounts or kinds of information about each spatial condition. These controls must be explicit when interpreting a potential coverage–specialization trade-off.

### Execution settings alter outcomes for the same checkpoint

A0 and A2 expose the same ACT weights through different execution conventions. A0 executes six actions from a predicted sequence without temporal ensembling. A2 replans at each step and applies temporal ensembling. Across the nine selected student checkpoints, A0 had higher 13-condition macro success for 7 models; random/303 and balanced/303 favoured A2 (Fig. 3). The preferred setting was therefore not universal, even within this fixed training design.

Pooled valid success counts were 2133/11,556 for A0 and 1591/11,556 for A2. These totals describe the registered mixture of policies and conditions; they do not provide thousands of independent training replications. Shared resets and shared demonstration sources require the unit of inference to remain visible. We therefore report each checkpoint's paired mode comparison and refrain from a model-population significance claim based on the pooled rollouts.

The comparison also changes action cadence and temporal ensembling together. It establishes sensitivity to the combined execution convention, not a causal effect of temporal ensembling in isolation. Model selection introduces another distinction: the selected student checkpoints were five at 3,000 updates, two at 4,000 and two at 2,000, although all training runs completed 5,000 updates. This is the outcome of the registered offline selection rule. It motivates examining selection as a separate factor but does not justify replacing checkpoints retrospectively using test performance.

### A longer diffusion recipe improves home performance unevenly

The final study addressed low home success using an unchanged 24-demonstration pool. Four new optimizer seeds were trained under a short recipe with 1,000 updates and a cosine schedule denominator of 1,000, and a longer recipe with both values set to 4,000. Each trained checkpoint was evaluated on the same 150-reset development window. The same two initially successful resets were excluded in all eight cells, leaving 148 paired valid resets per seed.

Mean home success increased from 3.21% to 13.34%, an absolute increase of 10.14 percentage points (Fig. 4; Table 1). All four point estimates improved. Exact within-seed paired tests, adjusted over the four planned seeds, rejected zero difference for three seeds and did not reject for seed 4301. Keeping the unresolved seed alongside the other three shows that the effect was heterogeneous rather than uniformly resolved at the available precision.

This result narrows the interpretation of the low baseline. Performance on this pool and window changes substantially with the training recipe, so the measured low rate should not be treated as an immutable architectural property. The intervention nevertheless changes the update count and cosine schedule denominator together. It does not isolate the benefit of additional updates at a fixed schedule, and the longer recipe remains far from reliable absolute task completion. A relative improvement against a small baseline is not evidence of practical competence.

The comparison also reuses the development reset window used in preceding diagnostics. Its optimizer seeds are newly trained replicates, but its evaluation resets are not a newly reserved confirmatory test set. Diffusion inference uses a shared random stream within each frozen batch of ten. Environment resets are paired; identical policy-noise realizations have not been replay-verified. We therefore retain the paired tests as conditional analyses under their episode-independence assumptions, rather than presenting their P values as unconditional guarantees in the presence of batch dependence.

### Discussion

The completed evidence identifies three reasons to qualify a single success-rate claim. Spatial displacement changes comparisons among policy instances; demonstration allocation effects vary across trained students; and execution or training recipes alter outcomes without changing the nominal policy family. The studies do not resolve the contribution of every factor. Their value is to make these dependencies observable while preserving the identity and scope of each comparison.

The results also separate task learning from spatial robustness. Low home performance leaves limited room to measure further degradation and makes ratios to home unstable. A policy that fails frequently everywhere does not establish a narrow generalization boundary. Conversely, high local performance at one displaced position does not certify neighbouring positions. Describing finite, measured conditions is more defensible than interpolating a continuous reliability region from sparse axial tests.

The data-allocation result suggests a concrete next intervention. Independent expert collections should be crossed with optimizer seeds, while normalization, action execution and checkpoint selection are held to an explicit common contract. A new confirmation window should be separated from development decisions. Such a design would distinguish a spatial-allocation effect from variation in the particular examples and training trajectory. It should also report any home-performance cost, rather than optimizing shifted performance in isolation.

A separate six-checkpoint spatial-response study has been implemented but has no formal results in this manuscript. Its development rollouts test pipeline integrity and recovery, not the scientific hypothesis. The present paper stands on completed experiments and does not depend on that future study producing a favourable outcome. It can therefore be read as a completed empirical account of conditional performance, rather than as a prospective claim about an unfinished intervention.

The main limitations are one simulated task, one underlying demonstration collection for each controlled comparison, few optimizer replicates, non-isolated execution and recipe changes, and reused development resets in the diffusion study. Historical ACT–diffusion comparisons additionally confound training provenance. No physical-robot transfer, general architecture superiority, coverage equivalence or new acquisition algorithm has been established. A reproducible record of these limitations is necessary to turn subsequent improvements into interpretable evidence rather than another change in an uncontrolled performance number.

## References

1. Zhao, T. Z., Kumar, V., Levine, S. & Finn, C. Learning fine-grained bimanual manipulation with low-cost hardware. *Robotics: Science and Systems XIX* (2023). [doi:10.15607/RSS.2023.XIX.016](https://roboticsproceedings.org/rss19/p016.html).
2. Chi, C. et al. Diffusion policy: visuomotor policy learning via action diffusion. *Robotics: Science and Systems XIX* (2023). [doi:10.15607/RSS.2023.XIX.026](https://roboticsproceedings.org/rss19/p026.html).
3. Ross, S., Gordon, G. & Bagnell, D. A reduction of imitation learning and structured prediction to no-regret online learning. *Proc. Mach. Learn. Res.* **15**, 627–635 (2011). [Publisher record](https://proceedings.mlr.press/v15/ross11a.html).
4. McNemar, Q. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika* **12**, 153–157 (1947). [doi:10.1007/BF02295996](https://link.springer.com/article/10.1007/BF02295996).
5. Holm, S. A simple sequentially rejective multiple test procedure. *Scand. J. Stat.* **6**, 65–70 (1979). [Publisher archive](https://www.jstor.org/stable/4615733).
6. Wilson, E. B. Probable inference, the law of succession, and statistical inference. *J. Am. Stat. Assoc.* **22**, 209–212 (1927). [doi:10.1080/01621459.1927.10502953](https://www.tandfonline.com/doi/abs/10.1080/01621459.1927.10502953).

## Tables

**Table 1 | Within-seed home response to the diffusion training recipe.** Short denotes 1,000 updates with cosine denominator 1,000; long denotes 4,000 updates with denominator 4,000. Each cell attempted 150 episodes and each contrast retained 148 jointly valid resets. Gain/loss counts refer to long-only and short-only successes. Exact two-sided paired-binary P values are Holm-adjusted within the four-seed family. Their inferential interpretation is conditional on the assumptions discussed in Methods.

| Optimizer seed | Short recipe | Long recipe | Difference (pp) | Gain / loss | Exact P | Holm P |
|---|---:|---:|---:|---:|---:|---:|
| 4301 | 6/148 | 13/148 | +4.73 | 10 / 3 | 0.0922852 | 0.0922852 |
| 4302 | 4/148 | 21/148 | +11.49 | 19 / 2 | 0.000221252 | 0.000663757 |
| 4303 | 4/148 | 18/148 | +9.46 | 16 / 2 | 0.00131226 | 0.00262451 |
| 4304 | 5/148 | 27/148 | +14.86 | 24 / 2 | 1.04904e-05 | 4.19617e-05 |

## Figure legends

![Local policy response](figures/fig1_local_response.png)

**Fig. 1 | Local spatial confirmation for fixed policy instances.** Points show successes divided by valid episodes for ACT A0, ACT A2 and the historical diffusion policy at three conditions; each point has 100 valid resets. Bars are pointwise Wilson 95% intervals,<sup>6</sup> conditional on episode independence, and are not simultaneous intervals or confidence bounds for a workspace region. The conditions share reset seeds. Historical ACT and diffusion training provenance differs. The three planned paired comparisons are reported in the main text and source-data tables; home was not a primary comparison.

![Demonstration allocation](figures/fig2_coverage.png)

**Fig. 2 | Demonstration-allocation results across models and execution settings.** Thin lines and small circles identify three trained runs per allocation; larger squares and thicker lines show their descriptive means. Each point is an equal-condition macro success rate: one condition at home and four signed axis conditions at each non-zero displacement. Panels show A0 and A2. Colours identify home-only, random and balanced allocations at equal selected demonstration count. Connecting lines organize categorical regional summaries and do not interpolate a spatial success surface. No population confidence interval is inferred from three runs.

![Execution settings](figures/fig3_execution.png)

**Fig. 3 | Same-checkpoint sensitivity to execution setting.** Bars show A0-minus-A2 success differences, in percentage points, using equal weight over 13 conditions for each selected checkpoint. Labels give allocation and optimizer seed. A0 executes six actions without ensembling; A2 replans each step with temporal ensembling. Thus, the contrast combines cadence and ensembling. The nine bars are individual trained models from a shared study, not independent samples of policy architectures.

![Training recipe](figures/fig4_recipe.png)

**Fig. 4 | Home performance under two diffusion recipes.** Left, each line connects the two separately trained recipe endpoints for one optimizer seed on the fixed 24-demonstration pool. Right, paired risk differences on 148 jointly valid resets; labels above bars give gain/loss discordant counts. There are four optimizer-seed pairs and no model-population error bars. The update count and schedule denominator change together. Evaluation uses the reused development window, and the per-seed exact and Holm-adjusted tests are retained in Table 1.

## Methods

### Task, observations and outcome definition

The environment is a MuJoCo robotic-arm implementation of planar T-shaped-object pushing. It should not be treated as an interchangeable implementation of every benchmark called PushT. The robot and cameras remain fixed during the spatial interventions. Policies receive two 224 × 224 RGB images and a five-dimensional joint state. Their two-dimensional action is an absolute planar control target, with a control interval of 0.1 s. The evaluation limit is 1,000 control steps.

At step t, success is defined by the conjunction ||b_t − g_t||₂ ≤ 0.015 m and |wrap(θ_t − θ_g)| ≤ 5°, where b and g are object and target centres. Neural-policy evaluation terminates on first attainment of this predicate or the episode limit. The implementation compares its recomputed predicate against the environment termination flag. Resets already satisfying the predicate remain recorded with an initial-success label and are excluded from valid-success denominators. A timeout is an observed task failure; missing or invalid technical evidence is not silently converted into a policy failure.

Target-only translation modifies the target position. Joint translation modifies both target and initial object position by the same offset. Joint translation preserves their relative initial displacement and orientation but changes their configuration relative to the arm and camera images. “Interpolation” at ±10 mm and “extrapolation” at ±30 mm refer to geometric locations relative to the ±20 mm demonstration positions, not to a proven support relation in policy-observation space.

### Historical policies and local confirmation

The local confirmation uses one existing ACT checkpoint and one existing diffusion checkpoint. ACT A0 executes six actions per prediction sequence with no temporal ensembling. ACT A2 replans at each control step with temporal-ensemble coefficient 0.01. The ACT prediction chunk length is 16. The historical diffusion configuration uses a DDPM scheduler with 100 diffusion timesteps. These are the specified policy instances, not matched retraining experiments across architectures.

Local confirmation evaluates home, target x +20 mm and joint x +20 mm on seeds 34000–34099. The seeds are shared across compared policies and separate from those used to explore the candidate conditions. The three primary contrasts are those listed in Results. Their execution plan was locally frozen; no external preregistration is claimed. The older exploratory and seven-condition confirmation evidence is contextual and is not pooled into these tests.

### Simulation expert and student data

The expert enumerates contact and pushing primitives and scores candidate action sequences using privileged simulator state in independent state copies. Collection attempts are bounded at 500 control steps, 25 pushing primitives and 240 s, with up to 48 candidate actions. Accepted trajectories must satisfy action and timing constraints, avoid initial success, attain the pose tolerance and retain it for ten steps. Replay qualification uses a maximum generalized-position deviation of 10⁻⁶. This additional hold requirement differs from neural-policy first-attainment success.

The 248-attempt collection comprises 172 train, 38 validation and 38 test attempts; 243 trajectories were accepted, with rejected attempts retained. The controlled student study uses a specified subset of 40 accepted training demonstrations: 24 at home and four at each of four target x/y ±20 mm locations. Each student selects 20 trajectories. The balanced allocation takes four per location; home-only and random use the rules given in Results. Shared action/state normalization is computed from the 40 training candidates, with validation and test excluded. Image normalization uses ImageNet constants. These shared preprocessing inputs are part of the protocol, not hidden independent information available only to the home-only group.

### Student training and checkpoint selection

Nine ACT students cross three allocation groups with optimizer seeds 101, 202 and 303. Corresponding selection seeds are 901, 902 and 903. Students start with randomly initialized policy parameters and an ImageNet-initialized visual backbone. Each run performs 5,000 Adam updates with microbatch four, four-step gradient accumulation, learning rate 10⁻⁴, weight decay 10⁻⁶, gradient clipping at 10 and 500 warm-up updates, followed by cosine decay. Computation uses float32. This yields an effective batch size of 16 without claiming equal effective exposure across different trajectory compositions.

Checkpoints are saved every 1,000 updates and selected by action L1 on independent validation trajectories at the five supported target locations. Four fixed observation times per validation trajectory are used, padding is masked, and trajectories receive equal weight. The selected steps are recorded in the accompanying selection table. Sparse offline action validation is not the same objective as closed-loop success. Final rollout outcomes were not used to replace a selected checkpoint.

Each selected model is evaluated under both A0 and A2 at home and the signed x/y target displacements of 10, 20 and 30 mm. Every model and condition uses reset seeds 80000–80099. Thus each model contributes 2,600 planned records. The paired valid condition/reset membership is identical across the two modes. All registered evaluation stages completed; the historical full-suite verifier returned PASS without skipped matrix stages.

### Diffusion training-recipe experiment

Four optimizer seeds, 4301–4304, are trained on the same ordered 24-demonstration home split. The short recipe uses 1,000 updates and cosine denominator 1,000; the long recipe uses 4,000 updates and denominator 4,000. Models are compared at these specified endpoints, rather than by selecting an intermediate checkpoint using rollout performance. The saved training manifests, checkpoint receipts and pre/post-processing files identify the exact implementation. The contrast changes both optimization duration and schedule and therefore estimates a recipe effect.

Each of the eight endpoint checkpoints is evaluated at home for 150 resets, 86000–86149, with a 1,000-step limit. The two initial-success resets, 86037 and 86105, are excluded in every cell. Diffusion inference runs in fixed groups of ten, seeded from the minimum inference seed in each batch. A shared stochastic stream means a per-episode seed field does not establish an independent generator. No new replay verification of policy noise was performed for this manuscript. The window was used in earlier diagnostics and is described as development evidence throughout.

### Statistical analysis

Per-condition success is the number of successful valid records divided by the valid-record count. Pointwise Wilson intervals use z = 1.96. These intervals assume episode-level independence and do not account for all dependence induced by shared reset sets, models or batch random-number streams. They are presented as conditional model-based summaries rather than guarantees of population coverage.

For a paired contrast, only reset keys valid in both cells are included. Let g be successes in the second cell only, l successes in the first only, and n the jointly valid count. The paired risk difference is (g − l)/n. The two-sided exact paired-binary P value is min[1, 2 × Σ from k = 0 to min(g,l) of choose(g+l,k) / 2^(g+l)], with P = 1 when there are no discordances. Holm correction is applied separately to the locally planned three-comparison family and the four new within-seed recipe comparisons. The families are not enlarged after observing outcomes. Shared batch randomness limits a strict independent-pair interpretation of the diffusion tests; no model-population conclusion depends on them.

Student regional rates give equal weight to the four directions at each non-zero radius. Group summaries give equal weight to the three trained runs and use the sample standard deviation when variation is tabulated. Execution-mode contrasts are formed within each selected checkpoint. Pooled success counts are descriptive only. No student coverage superiority, equivalence test, monotone radial model or continuous spatial boundary is claimed. The experiment contains few training replicates and no independently recollected demonstration cohorts.

### Evidence verification and computational reproducibility

The manuscript build independently reopens the 900 local-confirmation episode records, 23,400 student records and 1,200 new-seed diffusion records. It checks membership against frozen job keys, recomputes recorded job hashes, compares policy/condition/reset metadata and reconciles success and validity counts with each gate. Student regional means and standard deviations are recomputed and compared with the completed-study tables. Diffusion paired counts and exact/Holm tests are recomputed from raw episode outcomes. Figure data and quoted quantitative values are generated from these calculations.

This manuscript audit is a JSON identity/count audit, not a new rollout or a complete trace rehash. The prior accepted evidence packages retain their own trace-audit scopes. In particular, the N8 correction package documents full record/trace-integrity coverage over its registered ten evaluation nodes, while expressly distinguishing integrity from simulation replay. The build manifest records source hashes and node-level record-bundle digests. Software environment and hardware details must be taken from the historical manifests, not inferred from the machine used to typeset this paper. No current training, evaluation, seed selection or success threshold was changed to prepare the manuscript.

### Data availability

Per-figure source tables, recomputed outcome tables and an input-hash manifest accompany this manuscript package. Full episode records, traces, demonstration files and checkpoints remain in the local project. They have not been deposited in a public archive, and no public accession is claimed. Before submission, the authors must approve the releasable scope, third-party conditions and reviewer-access mechanism and provide an appropriate persistent data link.

### Code availability

The local package includes the manuscript and figure builder and a consistency verifier. Experiment coordinators and evaluation code are retained in the project with their recorded identities. No public code release is claimed. A release archive and persistent repository link require author approval and must include the exact historical configurations and third-party dependency information needed to reproduce the reported experiments.

## Acknowledgements

Acknowledgements require confirmation by the authors; none have been inferred from the project files.

## Funding

Funding sources and grant identifiers have not been supplied and must be confirmed by the authors.

## Author contributions

Author identities and individual contributions must be confirmed before submission. No allocation of human authorship or contributions has been inferred.

## Competing interests

The authors must provide a factual competing-interest declaration. Absence of a supplied declaration is not a declaration of no competing interests.

## Additional information

**Correspondence:** Corresponding-author details are pending author confirmation.

**Supplementary information:** The accompanying source-data tables, source audit, build receipt and claim checks document the numerical evidence and its scope. Further historical manifests and validation records remain in the local repository.

**AI assistance:** AI assistance was used in drafting, restructuring, numerical-audit code and figure generation. Figures are deterministic plots of recorded data. Human authors must verify all statements, references and analyses and approve the final manuscript and disclosures before submission.
