# Outcome-trained feedback under a fixed visual-query schedule

**Working methods protocol, not a completed manuscript.** The development campaign and all 60 final evaluation units are now complete. The prospective benefit and retention screen failed: frozen base 11/20, fresh joints 5/20 and held joints 5/20. Full results are preserved in RESULTS_SECTION_DRAFT.md and the linked original evidence. Independent replication and method effectiveness remain unestablished. This document preserves the implemented method and the evidence required for the original long-term objective; it does not modify the delivered short01 V2 paper.

## Research question

Can a compact controller trained from its own task outcomes improve complete-task performance and retain existing successes while preserving the frozen base policy and its visual-query schedule? A second question is whether current joint measurements between visual queries provide a useful increment over holding the joint measurements fixed at the start of each action chunk.

The present experiment is a capability baseline and an information ablation. Residual reinforcement learning, per-step corrections and policy refinement are established techniques. A successful pilot would motivate further investigation; it would not establish a new algorithm or independently validated generalization.

## Task and observations

The simulation uses two 224-by-224 RGB cameras, five measured joint coordinates and absolute planar commands to the robot's motion-capture target. The task goal is a distinct scene marker. Neither actor nor critic receives the numerical goal pose, object pose, contact state or an outcome-derived deployment gate. Simulator state is used for reward, termination and evidence recording.

Success is the first simultaneous occurrence of position error at most 15 mm and absolute wrapped yaw error at most 5 degrees. Each episode has a deadline of 1,000 control actions. The environment operates at 10 Hz, with the original native integration interval and action semantics unchanged. This is a simulation study; action-space bounds do not constitute a certified physical safety envelope.

## Frozen base and residual observations

The base controller is the designated source-6101 control endpoint after 3,000 supervised updates in the preceding same-source data comparison. Its full checkpoint hash is `8e55436754f9fc67dac9a1693132543987eb93533876fa2b7478b37cb2d7654b`; the corresponding head export hash is `890d4a94cdee4a88748378a9be102188c8ccda23be4d031de9551d99646b7cff`. This endpoint was fixed before the new outcome-learning campaign.

Empty residual replay does not mean learning the whole task from scratch. The base inherits task-trained visual weights and prior demonstration-based control training. The full historical teacher pretraining data and compute are not established here; the new interaction count must not be presented as the total data or training cost of the deployed system. This trial uses one fixed conditional representation, not a replication over independently pretrained visual encoders.

At control indices 0, 6, 12 and so on, the base processes the genuine current and previous observation frames. Its task-trained CNN and spatial projection are frozen. The resulting 266-dimensional input contains the two joint frames and spatial coordinates from both cameras. The base emits six physical commands, which remain in its queue until the next visual query.

Both residual learners act at every control step. Their observation contains the cached 266-dimensional base input, a five-dimensional joint block, the two-dimensional current base command in the original normalized action coordinates, a six-dimensional queue-position indicator and the elapsed-control fraction. The total dimension is 280.

The fresh arm uses current measured joints in the additional joint block. The held arm repeats the current-frame joints from the chunk-start input until the next scheduled visual query. Their critics obey the same information boundary. The current base command, queue position and elapsed time are available to both arms. No future executed action enters the current observation.

Both arms use the same visual-query rule, not necessarily the same actual number of queries or identical observed images. Their policies induce different trajectories, rewards and episode lengths. The estimand is therefore a feedback-training-package effect. It is not an isolated causal effect at matched intermediate physical states, and the partially observed inputs do not justify treating the problem as a fully observed Markov process.

## Action and learning rule

Each actor has two hidden layers of width 128 and outputs the mean and log standard deviation of a two-dimensional Gaussian. A hyperbolic tangent maps a sample to normalized residual coordinates. The log standard deviation is restricted to the interval [-5, 0]. Initial mean outputs are zero and initial log standard deviations are -2. Thus deterministic mean deployment initially preserves the base command, while stochastic exploration is nonzero.

For each axis, the physical residual scale is the smaller of 10 mm and the positive remaining margin to the native action-space limit. A nonpositive margin or invalid base command stops the run. There is no second clipping operation that would silently change the action recorded by the critic. The original demonstration minima and maxima define normalization, not physical command limits.

Collection uses a fixed Bernoulli mixture: the base command is supplemented by a sampled residual with probability `min(1, n/20000)`, where n is the arm's number of committed real controls. Otherwise the applied residual is zero. Replay stores the action actually applied. This mixture is a collection rule only; the SAC targets and actor loss use the current continuous actor distribution. The entropy term uses normalized residual coordinates and the tanh change-of-variables correction.

Training uses twin-Q SAC, discount factor 0.999, fixed entropy temperature 0.0001, Adam learning rate 0.0003, batch size 256 and target interpolation coefficient 0.005. The algorithmic reference is [Haarnoja et al., Soft Actor-Critic Algorithms and Applications, v2](https://arxiv.org/html/1812.05905v2); the particular local hyperparameters are fixed choices, not claimed universal defaults. There is no hyperparameter search, teacher-action loss, privileged dense shaping or reuse of the earlier supervised action-effect predictor as a critic.

The reward is one on the first task success and zero otherwise. The 1,000-control deadline is part of the finite task, represented in the observation; success and that deadline both disable bootstrapping. A user pause or an interrupted measurement does not become an artificial zero-reward terminal transition. Discounting and entropy regularization make this objective different from undiscounted within-deadline success probability; final evaluation uses the original success criterion.

The distinction between a genuine finite task deadline and an external sampling cutoff follows [Pardo et al., Time Limits in Reinforcement Learning, ICML 2018](https://proceedings.mlr.press/v80/pardo18a.html). Its applicability depends on the explicit finite-horizon formulation above; it does not justify suppressing bootstrap at an arbitrary interrupted rollout.

Each arm starts with empty replay and zero real exposure. The first update follows 4,096 genuine transitions, with one update bundle per four subsequent controls, including the first eligible bundle at 4,096. Each arm has at most 30,977 update bundles. No fixture parameters, duplicated resource-test samples or fixture random states enter the formal campaign.

## Sampling and evaluation

The two training arms use the same predeclared list of 128 training reset IDs and independent real interactions. Their initialization, algorithm, sampling rules and upper budgets agree; their realized exposure does not have to agree. Invalid or initially successful resets remain recorded without replacement. Absence of an ID match in declared metadata does not establish disjoint physical states or independence from unknown teacher pretraining.

The final deterministic actors and the frozen base are evaluated contemporaneously on 20 previously opened development roots, producing 60 registered units. All evaluation units must be valid for the registered screen. Final actors are fixed by the training schedule; no intermediate checkpoint is selected based on results. The run stops both learners if either has zero training successes in a complete paired block of 32 attempts per arm.

The practical development screen for a residual requires positive paired net gain over the same-run base, no more than half as many losses as rescues, at least 12 successes out of 20 and full evaluation validity. A positive fresh-minus-held count is an additional developmental flag. Paired intervals crossing zero leave the mechanism difference unresolved. The opened roots and one training realization per arm cannot establish independent confirmation.

## Resources, recovery and evidence

The new campaign has a prospective four-hour activity limit: 600 seconds for preparation, 10,800 for training, 2,400 for evaluation and 600 for audit. Phase budgets cannot be borrowed or enlarged. The new persistent-storage cap is 1 GiB. Earlier resource-screen failures and their costs are retained separately; the new allowance does not rewrite them.

A compact journal stores shared visual-query tokens and commands once, with indexed transition records. Checkpoints retain both actors, critics, target networks, Adam states, owned random generators, replay indexes, committed journal prefixes and the episode/phase cursor. Explicit pause requests are serviced at complete episode boundaries. Unfinished physics after a failure is retained as unknown and is not silently replayed. Source fingerprints and full initial-state records support identity checks. Sparse archived RGB images and all query hashes do not support reconstructing every CNN call from pixels.

## Evidence required before the long-term paper can be completed

The closest assessed work includes [ResiP, v2](https://arxiv.org/html/2407.16677v2), [Policy Decorator, v1](https://arxiv.org/html/2412.13630v1) and [Residual Off-Policy RL for Finetuning Behavior Cloning Policies, v2](https://arxiv.org/html/2509.19301v2). They establish substantial prior art for frozen-base residual control and online policy refinement. Their architectures, observation assumptions and experiments differ from this campaign; neither their reported benefits nor the current information ablation establish a new local contribution. The final contribution statement must identify a precise supported distinction or remain an empirical capability claim.

| Requirement | Current status |
|---|---|
| Implemented compact actor, information boundary and genuine online transitions | Implemented and executed in the closed development campaign |
| Complete paired development outcome and retention accounting | Complete: both residuals failed the prospective gain and retention screen |
| Independent reconstruction of outcomes, commands, costs and exclusions | Terminal archive audit passed; unavailable RGB limits remain explicit |
| A contribution distinguishable from the closest residual-learning methods | Not established |
| Independent training and state/data replication after method freeze | Not executed |
| Final standalone policy, deployment latency and memory measurements | Not measured for the new actors |
| Complete English manuscript with verified figures, claims and citations | Pending the scientific evidence above |

No result is inferred from the number of updates or a training success. A negative or incomplete campaign must remain visible. The original long-term objective is unchanged: an effective lightweight control method, independent validation and a complete high-quality academic paper.
