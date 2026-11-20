# Related Work — goal-displacement diagnosis on visual-motor policies

**Overlap flag (checked 2026-11-20).** No located prior work (a) decomposes displaced-goal failures into our four outcome classes — both-hit / memorized-home push / goal-following / neither — or (b) compares the same set of low-cost countermeasures (visual augmentation, goal-varied demonstrations, relative actions, execution horizon) head-to-head on the same policies. The closest adjacents are `nam2026anygoal` (goal-shifted task variants for *world models*, not policy-outcome diagnosis), `doshi2024pst` (OOD evaluation on a PushT variant, fixed goal), and `zeng2026openloop` (execution horizon, fixed goal). If the architect knows of a paper that does the four-class diagnosis or this countermeasure comparison, it must be added here.

Each entry below was verified against its arXiv abstract page, Crossref record, or publisher page on 2026-11-20 (authors/title/year). "Relation" says what it did and what it did not do relative to this paper.

## Policy baselines

- `chi2023diffusion` — Chi et al., *Diffusion Policy*, RSS 2023 (arXiv:2303.04137). Introduced PushT and the receding-horizon diffusion policy we evaluate; evaluates at a fixed goal only — does not test displaced goals.
- `zhao2023act` — Zhao et al., ACT, RSS 2023 (arXiv:2304.13705). Source of action chunking and temporal ensembling; no displaced-goal or outcome-decomposition evaluation.
- `ross2011dagger` — Ross, Gordon & Bagnell, DAgger, AISTATS 2011 (PMLR v15). Framed covariate shift between demonstration and rollout states; iterative data aggregation only, no spatial displacement analysis.
- `brohan2022rt1` — Brohan et al., RT-1 (arXiv:2212.06817). Large-scale BC with broad task coverage; robustness evaluated by task variation, not within-task spatial displacement.
- `jang2022bcz` — Jang et al., BC-Z, CoRL 2022 (arXiv:2202.02005). Zero-shot language-goal generalization via large demonstration corpora; does not diagnose object/goal displacement failures.
- `brohan2023rt2` — Brohan et al., RT-2, CoRL 2023 (arXiv:2307.15818). VLA transfer from web data; reports emergent generalization but no controlled spatial-shift protocol.
- `oxe2024` — Open X-Embodiment Collaboration, ICRA 2024 (arXiv:2310.08864). Cross-embodiment dataset and RT-X models; breadth eval, not per-task failure decomposition.
- `fu2024mobilealoha` — Fu, Zhao & Finn, Mobile ALOHA, RSS 2024 (arXiv:2401.02117). Extends ACT to mobile bimanual tasks via co-training; chunk recipe unchanged, no displaced-goal probe.
- `black2024pi0` — Black et al., π0 (arXiv:2410.24164). Flow-matching VLA; evaluates generalist capability, not within-task goal displacement.

## Decomposed / out-of-distribution evaluation

- `kirk2023survey` — Kirk et al., JAIR 2023 (arXiv:2111.09794). Taxonomy of zero-shot generalization axes (dynamics, observations, rewards); conceptual framing, no manipulation benchmarks.
- `packer2018assessing` — Packer et al. (arXiv:1810.12282). Interpolation/extrapolation protocol over environment parameters in classic control; same idea, different domain and no IL policies.
- `cobbe2019quantifying` — Cobbe et al., ICML 2019 (arXiv:1812.02341). CoinRun train/test split to quantify RL overfitting; motivates our held-out displacement cells.
- `doshi2024pst` — Doshi, Bagatella & Coros, ICRA 2025 (arXiv:2411.04056). Evaluates OOD object positions on a modified PushT with diffusion policies and reports failure boundaries; goal stays fixed and outcomes are only success/failure — no four-class diagnosis, no countermeasure comparison.
- `nam2026anygoal` — Nam et al. (arXiv:2610.26844). Builds goal-shifted variants of world-model benchmarks incl. PushT and shows recombination failures of learned dynamics; evaluates world models for planning, not closed-loop policy outcomes under a moved goal.
- `zhu2020robosuite` — Zhu et al. (arXiv:2009.12293). Modular tasks and controllers enabling layout variation; benchmark infrastructure, no displacement-failure study.
- `nasiriany2024robocasa` — Nasiriany et al. (arXiv:2406.02523). Large-scale simulated kitchens; varied scenes but success-only reporting.
- `mandlekar2023mimicgen` — Mandlekar et al., CoRL 2023 (arXiv:2310.17596). Generates demonstrations over object/config variations; measures coverage benefit, not what displaced-goal failures look like.
- `heo2023furniturebench` — Heo et al., RSS 2023 (arXiv:2305.12821). Reproducible long-horizon benchmark; evaluates at canonical task definition.
- `liu2023libero` — Liu et al., NeurIPS 2023 (arXiv:2306.03310). Lifelong-learning task suites; object/goal variation exists but is not decomposed into failure classes.
- `li2024simpler` — Li et al., SIMPLER (arXiv:2405.05941). Simulation eval calibrated to real-world success; about matching real outcomes, not spatial displacement.

## Statistical methodology for policy evaluation

- `agarwal2021rliable` — Agarwal et al., NeurIPS 2021 (arXiv:2108.13264). rliable: interval estimates and run-to-run variability; motivates our Wilson intervals and multi-seed reporting.
- `colas2018seeds` — Colas, Sigaud & Oudeyer (arXiv:1806.08295). Power analysis for seed counts in RL comparisons.
- `colas2019hitchhiker` — Colas, Sigaud & Oudeyer (arXiv:1904.06979). Guidelines for statistical comparison of RL algorithms.
- `mcnemar1947` — McNemar, Psychometrika 1947 (doi:10.1007/BF02295996). Paired-proportion test we use for same-seed contrasts.
- `holm1979` — Holm, Scand. J. Statist. 1979 (jstor:4615733). Multiple-comparison correction applied across planned contrasts.

## Data scale and coverage

- `mandlekar2021whatmatters` — Mandlekar et al., CoRL 2022 (arXiv:2108.03298). Systematic study of demonstration quality/quantity and checkpoint selection; recommends rollout eval over offline loss.
- `belkhale2023dataquality` — Belkhale, Cui & Sadigh, NeurIPS 2023 (arXiv:2306.02437). Data-quality and diversity axes for IL; complementary to our fixed-budget position-coverage question.
- `lin2024datascaling` — Lin et al. (arXiv:2410.18647). Data scaling laws for manipulation IL; scales quantity, does not vary goal positions.
- `laskey2017dart` — Laskey et al., CoRL 2017 (arXiv:1703.09327, arXiv title "Iterative Noise Injection for Scalable Imitation Learning"). Noise-injection countermeasure for covariate shift; a different remedy class than ours.

## Relative actions and equivariant representations

- `zeng2020transporter` — Zeng et al., CoRL 2020 (arXiv:2010.14406). Learns spatial displacement fields with translation-equivariant inference; architecture-level equivariance rather than action-reparameterization.
- `wang2024equidiff` — Wang et al., CoRL 2024 (arXiv:2407.01812). Embeds SO(2) symmetry into Diffusion Policy's denoiser for sample efficiency; symmetry in weights, not end-effector-relative actions.
- `simeonov2022ndf` — Simeonov et al., ICRA 2022 (arXiv:2112.05124). SE(3)-equivariant object descriptors for cross-pose transfer; representation-level, not a policy-execution comparison.
- `pan2023taxpose` — Pan et al., ICRA 2023 (arXiv:2211.09325). Learns task-specific cross-pose relations between object parts; handles goal variation by correspondence, not a study of why policies mis-target.
- `wang2021handeye` — Wang et al., IROS 2021 (arXiv:2103.00375). Hand-eye action space giving spatially-invariant control; the conceptual parent of our EE-relative action arm.

## Data augmentation

- `kostrikov2021rad` — Kostrikov, Yarats & Fergus, ICLR 2021 (arXiv:2004.13649). Random-crop/shift augmentation regularizes pixel RL; basis of our image-translation augmentation arm.
- `laskin2020curl` — Laskin, Srinivas & Abbeel, ICML 2020 (arXiv:2004.04136). Contrastive + crop augmentation for pixel RL.
- `chen2023genaug` — Chen et al., RSS 2023 (arXiv:2302.06671). Generative scene augmentation for unseen situations; synthesizes scenes rather than shifting the task goal.

## Action-chunk execution horizon

- `zeng2026openloop` — Zeng et al. (arXiv:2608.15938). Shows long open-loop execution mainly compensates for non-Markovian demonstrators in short-context policies; explains horizon effects at fixed goals, not goal-following under displacement.
- `lazzati2026chunking` — Lazzati et al. (arXiv:2608.02547). Analysis of why chunking helps BC; complementary mechanism study.
- `nie2026pace` — Nie et al., NeurIPS 2026 (arXiv:2606.00537). PACE: phase-aware online execution-horizon selection; improves success at fixed goals via kinematic boundaries.
- `liu2025bid` — Liu et al., ICML 2025 (arXiv:2408.17355). BID: test-time chunk selection balancing coherence and reactivity.

## Diffusion variants evaluated on PushT

- `prasad2024consistency` — Prasad et al., RSS 2024 (arXiv:2405.07503). Consistency Policy distillation for fast inference; benchmarks PushT at the canonical goal.
- `ze2024dp3` — Ze et al., RSS 2024 (arXiv:2403.03954). DP3 with point-cloud inputs; evaluates PushT-family tasks at canonical goals.

## Offline metrics vs closed-loop behavior and failure diagnosis

- `huang2026cimse` — Huang et al. (arXiv:2606.29898). CI-MSE: restrict validation error to task-critical segments; rank-correlates with rollout success where raw MSE fails — supports our claim that offline metrics cannot expose the home-push failure mode.
- `dong2026protracer` — Dong et al. (arXiv:2609.21369). ProTracer: proprioception-guided failure diagnosis attributing failures to phases; diagnosis tool, but classifies failure phases not outcome semantics under goal displacement.
- `li2024simpler` — (see above; sim-real success correlation).

## Closest prior work — what this paper adds

1. **doshi2024pst** — evaluates OOD *object* positions on PushT-like tasks and reports where policies fail. We additionally move the *goal* (with and without the object) and decompose failures into four outcome classes, which the binary success metric used there cannot express; we also compare four countermeasures on the same checkpoints.
2. **nam2026anygoal** — builds goal-shifted variants for *world-model* evaluation and shows learned dynamics break under goal shifts. We evaluate *closed-loop visuomotor policies* (not model rollouts) and measure what they actually do under a moved goal (push to memorized home vs follow the new goal).
3. **zeng2026openloop** — explains why open-loop chunk execution helps at fixed goals. We hold the standard recipe and ask a different question: whether the policy sees the goal at all; their horizon analysis explains execution quality, ours explains targeting.
4. **wang2024equidiff** — bakes symmetry into the policy to improve sample efficiency. We test cheaper interventions (data augmentation, goal-varied demos, relative actions) on already-trained baselines without architectural symmetry.
5. **huang2026cimse** — fixes offline-validation–rollout disagreement with a better metric. We show the converse direction matters too: a specific closed-loop failure mode (home-push) is invisible to success rates and offline losses alike, and needs explicit outcome decomposition.
