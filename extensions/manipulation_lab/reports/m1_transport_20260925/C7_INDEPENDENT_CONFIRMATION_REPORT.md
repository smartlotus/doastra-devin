# Independent Confirmation of an Exposure-Driven Imitation-Learning Effect for SO100 CubePlace: A Preregistered Negative Result with a Complete Seed-Level Bimodality Characterization

**Track:** L1 long-horizon research (CubePlace arm)
**Date:** 2026-09-25
**Status:** Confirmation executed per preregistration; verdict negative (1/3); conclusion downgraded per plan
**Scope:** This report is the C7 exit deliverable of `plans/20260924_cubeplace_first_class/RESEARCH_PROGRAM.md`. All experiments are simulation-only (SO100 MuJoCo), single-object pick-and-place, ACT policy (LeRobot 0.4.3.x API), development-scale budgets.

---

## Abstract

We preregistered an independent confirmation of an exposure effect discovered during development: on a fixed 19-episode expert queue, raising ACT training exposure from 1,000 to 10,000 updates increased the horizontal-displacement (dx) prediction amplitude ratio from 0.12% to 62.08% of the target signal, crossed a preregistered 0.25 gate, and coincided with the first lift-and-transport behavior in the program's history. Independent confirmation on a freshly collected queue with three new optimization seeds and a first-time-read test partition yielded a 1/3 pass rate (gate required ≥2/3) and is therefore **negative**. Post-hoc-integrated across both phases (n = 6 seeds, same recipe, two queues), seed outcomes separate perfectly by final validation L1 (all learn-mode seeds < 0.20; all no-learn seeds > 0.40; zero overlap), and the training-loss trajectories of no-learn seeds plateau at 0.36–0.38 *on the training set* — an optimization-basin phenomenon, not a generalization failure. We release the full decision log, per-update telemetry, and a restart-on-plateau protocol whose sample-out test is preregistered but not yet executed.

## 1. Background and Hypothesis Chain

The CubePlace arm began from a 0/20 closed-loop failure at 3,000 updates on a 64-episode queue. Seven preregistered hypotheses were sequentially falsified under a fixed 1,000-update development budget (H1 label sparsity; H2 goal-reference absence; H3 chunk averaging; H4 object-side reference; dose 4/8/12 monotone-flat; capacity 256 amplitude-only; channel×capacity interaction sub-additive). A phase decomposition over expert ground-truth labels localized the scarcest task signal: horizontal-displacement (dx) action frames, ~4 per episode at the standard 30 mm displacement, governed by the object-to-goal x-distance alone.

M1 (displacement enlargement, development queue, 3 seeds) raised same-recipe dx amplitude 5.7–22× over the R2 baseline but never crossed the 0.25 gate. The exposure ladder (same seed, deterministic prefix family, 1,000/3,000/5,000/10,000 updates) then produced a monotone 517× rise (0.12% → 1.79% → 7.71% → 62.08%), with the 10,000-update arm crossing the dx gate (sign accuracy 1.00) and producing lift milestones in 2/4 closed-loop episodes. A multi-seed replication returned 2/3 (38–62% among passes; one near-zero seed), which under the preregistered majority rule counted as "replicated" and froze the method for confirmation.

## 2. Confirmation Design (Preregistered Before Any C7 Data)

- **Queue:** freshly collected 20-episode expert set (seeds 878000–878019, displacement-enlarged reset profile; 20/20 success; dx-frame data gate passed), split 12/4/4.
- **Seeds:** three new optimization seeds (879101/879111/879121), disjoint from discovery.
- **Endpoints:** (i) test-partition dx gate (amplitude ratio ≥ 0.25 and MAE ≤ 0.75) in ≥ 2/3 seeds — the test partition was read for the first time in the program's history, for this measurement only; (ii) lift milestone in ≥ 1/4 episodes for ≥ 2/3 seeds on four never-before-used home resets (880300–880303).
- **Discipline:** thresholds frozen before launch; no re-reads, no seed replacement, no threshold movement.

## 3. Confirmation Result: Negative (1/3)

| Seed | Test dx amplitude | Test MAE | dx gate | Lift | Home |
|---|---|---|---|---|---|
| 879101 | 0.53% | 0.081 | ✗ | 0/4 | 0/4 |
| 879111 | **25.55%** | 0.065 | ✓ | **2/4** | 0/4 |
| 879121 | 0.11% | 0.078 | ✗ | 0/4 | 0/4 |

Primary endpoint 1/3 (Wilson 95% CI [6.1%, 79.2%]); behavior endpoint 1/3; home successes 0/12. Seed 879111 alone reproduced the full effect on every independent element (new queue, new seed, new resets, first test read), demonstrating that the discovered effect is real but seed-stochastic.

## 4. The Bimodality Characterization (n = 6, two queues, one recipe)

Integrating discovery and confirmation seeds:

| Seed | Final validation L1 | Test/val dx amplitude | Mode |
|---|---|---|---|
| 877101 | 0.082 | 62.1% | learn |
| 879111 | 0.105 | 25.6% | learn |
| 877111 | 0.180 | 37.9% | learn |
| 877121 | 0.409 | 0.06% | no-learn |
| 879101 | 0.409 | 0.53% | no-learn |
| 879121 | 0.580 | 0.11% | no-learn |

**Validation L1 separates the modes with zero overlap (< 0.20 vs > 0.40).** Per-update training telemetry (recorded inside checkpoints) shows: (i) training-loss trajectories of no-learn seeds are already fully separated from learn seeds by update ~1,000 (minimum no-learn 0.429 > maximum learn 0.324); (ii) the separation is a *training-set* plateau — no-learn seeds stall at 0.36–0.38 training loss at 10,000 updates while learn seeds reach 0.10 — ruling out overfitting; (iii) early gradient norms are indistinguishable (24.3 vs 23.6 mean over the first 1,000 updates), so the bifurcation is not telegraphed by gradient magnitude.

Pooled seed-level pass rate: 3/6 = 50% (Wilson 95% CI [11.8%, 88.2%]). The discovery phase's 2/3 and the confirmation's 1/3 are jointly consistent with a ~50% underlying "basin draw" probability.

## 5. Closed-Loop Failure Taxonomy (at 10,000 updates)

Stage decomposition of the four home episodes of the best seed (877101): 2/4 episodes never establish gripper-object contact (approach alignment failure); 2/4 episodes grasp, lift to 71–72 mm (expert: 85 mm), transport 85–90 mm horizontally, then release ~30 mm from the goal (placement tolerance 18 mm) with nearly identical error vectors across episodes (dx −23 to −28 mm, dy +12 to +16 mm) — a systematic placement offset followed by policy stall. The final-place-release-stabilize phase remains unlearned at every exposure level tested.

## 6. Threats to Validity

- n = 3 per phase, n = 6 pooled; the 50% rate estimate is wide.
- The plateau-rule threshold (mean training loss over updates 751–1,000 > 0.40) is calibrated in-sample on the same six seeds; its sample-out test is preregistered (experiment_007) but **not** reported here.
- Single queue per phase; queue-level variance is not separately identified from seed-level variance at this n.
- Teacher-frame amplitude is a prediction-quality endpoint; no claim of task competence is made anywhere (home successes remain 0 across all 16 measured episodes at 10,000 updates).

## 7. Conclusions

1. The exposure effect on dx prediction quality is **real and large** (517× across the ladder; gate-crossing at 10,000 updates) but **not independently confirmable at the method level** because seed-level optimization outcomes are bimodal at approximately 50%.
2. The bimodality is an **optimization-basin phenomenon**: identifiable by training-loss trajectory by ~10% of the budget, invisible in early gradient statistics, and not a generalization artifact.
3. Consequently, the plan's confirmation gate fails and the method's claim is downgraded per the preregistered rule. The productive next steps are not more exposure but basin control: restart-on-plateau selection (preregistered, pending sample-out), learning-rate scheduling, or longer-horizon optimization — each requiring its own preregistration.

## 8. Artifacts and Reproducibility

All runs are archived under `runs/` and `datasets/` with SHA-256 identity manifests; every decision point is logged (`reports/m1_transport_20260925/experiment_003–007/`), including this report's own preregistration. Key artifacts: exposure ladder (`experiment_003`), replication (`experiment_005`), confirmation (`experiment_006`), plateau analysis tool (`scripts/analyze_convergence_bimodality.py`), and the restart-arm driver (`scripts/run_restart_arm_20260925.py`).
