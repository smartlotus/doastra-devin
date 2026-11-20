# Research Findings and Open Questions After N9

Date: 2026-09-27. Track: L1 / PushT. Status: completed baseline study; method effectiveness unproven.
Primary evidence: reports/n9_spatial_response_5703c375964a/final/.
S1 remains a completed separate manuscript. CubePlace is a parallel task and is not reassessed here.

## 1. Evidence validation

N9 completed at 20:39 China time on September 27. The final report was generated at 20:40.
- 78/78 cells PASS; 7,800 attempted records; 24 initial-success exclusions; 7,776 valid observations.
- No missing/failed cells or technical-failure cells in REPORT.json.
- This review independently reopened all 7,800 episode JSON records and reconciled successes, valid counts, 100 observed rows and 100 unique reset seeds per cell against RESPONSE_CURVES.csv.
- All 15,991 input hashes listed by REPORT.json matched current files. All OUTPUT_HASHES.json entries matched.
- This establishes file and numerical consistency, not a simulator replay or an exhaustive proof that the measurement contract is correct.
- Final accumulated time: 219,049.6 seconds, or 60.85 active hours. The original 72-hour and later 102-hour operational budgets remain historical facts, not performance estimates.

Formal evaluation window: 91000–91099. Once used for the selection of subsequent methods, conditions or hypotheses, these outcomes are development evidence for those later decisions.

## 2. Main conclusion

These six fixed policies exhibit directional and seed-dependent spatial responses, rather than a uniform distance-driven collapse. A useful next hypothesis is that pair-specific failures might guide data selection. N9 has not demonstrated that such selection improves a policy, and it has not separated spatial sensitivity from stochastic outcome variation.

The project has completed an auditable spatial baseline. It has not established a universal boundary, a novel algorithm, architecture superiority or cross-task transfer.

## 3. Absolute performance and directional effects

Family means below average checkpoint-level rates. They are descriptive; optimizer seeds do not replicate the demonstration-generating process.

| Condition | ACT mean success | Diffusion mean success |
|---|---:|---:|
| Home | 16.50% | 11.75% |
| Joint x -20 mm | 15.00% | 8.75% |
| Joint x +20 mm | 10.50% | 5.50% |
| Joint y -20 mm | 18.50% | 8.25% |
| Joint y +20 mm | 12.00% | 11.25% |
| Target x -20 mm | 16.67% | 7.83% |
| Target x +20 mm | 13.27% | 6.12% |
| Target y -20 mm | 6.57% | 5.56% |
| Target y +20 mm | 14.00% | 13.50% |

Target-only conditions have different eligibility denominators: x-20 and y-20 have 99; x+20 has 98; y+20 has 100. Marginal differences across these rows are not automatically paired effects.

### Finding A: joint x +20 mm is a shared candidate stress condition

Successes decline in all six models:
ACT 3101: 15 -> 11; ACT 3102: 18 -> 10;
Diffusion 4301: 6 -> 5; 4302: 8 -> 5; 4303: 14 -> 6; 4304: 19 -> 6.
All denominators are 100.

This consistency supports a targeted follow-up. It is a post-observation condition choice, not a preregistered discovery with six independent data-cohort replications. Shared resets and one demonstration pool constrain inference.

### Finding B: target y -20 and joint y -20 behave differently

ACT's target-only y-20 mean is 6.57%, while its joint y-20 mean is 18.50%.
For Diffusion they are 5.56% and 8.25%.

This motivates auditing relative geometry, robot/object approach and target visibility. It does not prove a visual-representation failure. Target-only shifts alter initial relative task geometry and eligibility; joint shifts preserve object-target relative geometry while changing their relation to robot/camera.

### Finding C: a single radius hides heterogeneity

| Model | Home | Mean joint delta at 10 mm | Mean joint delta at 20 mm |
|---|---:|---:|---:|
| ACT 3101 | 15% | -1.50 pp | -1.25 pp |
| ACT 3102 | 18% | -3.50 pp | -3.75 pp |
| Diffusion 4301 | 6% | +2.25 pp | +0.50 pp |
| Diffusion 4302 | 8% | +2.50 pp | -0.25 pp |
| Diffusion 4303 | 14% | -2.00 pp | -5.50 pp |
| Diffusion 4304 | 19% | -4.75 pp | -8.00 pp |

ACT family means are -2.50 pp at both radii; Diffusion means are -0.50 and -3.3125 pp.
Thus a universal monotone failure radius is not supported. Lower-home models also have less room to lose success; their small or positive deltas do not automatically mean better generalization.

Existing approximate block-bootstrap 95% intervals:
- ACT3101: 10mm [-8.50,+4.25], 20mm [-7.25,+3.25] pp.
- ACT3102: 10mm [-10.76,+2.50], 20mm [-9.75,+1.00].
- DP4301: 10mm [-0.25,+4.50], 20mm [-2.25,+3.25].
- DP4302: 10mm [-0.25,+5.75], 20mm [-4.00,+3.25].
- DP4303: 10mm [-8.00,+2.75], 20mm [-11.50,+0.50].
- DP4304: 10mm [-13.25,+2.75], 20mm [-16.00,-0.75].

Only the last of these 12 exploratory intervals excludes zero. They are not simultaneous intervals or a confirmatory significance family; ten bootstrap blocks are few.

## 4. The most useful research lead: success turnover

Marginal success can conceal changed solved episodes:
- ACT3101, target y+20: 15 -> 15 successes, but 11 losses and 11 gains; only four home successes persist.
- ACT3102, joint y-20: 18 -> 18, but ten losses and ten gains; eight successes persist.
- DP4302, joint x-10: 8 -> 17, with four losses and thirteen gains. Better marginal success coexists with loss of half the home-success cases.

For joint x+20, retained home successes are 5/15, 4/18, 1/6, 1/8, 4/14 and 3/19 across the six models. These small denominators make conditional-failure rankings uncertain.

Research question: does a paired failure descriptor predict which additional demonstrations improve future performance better than ordinary failure rate or balanced selection?

Important alternative explanation: some turnover may arise from policy randomness or hidden state/reset differences. N9 has one realization per cell/reset, not repeated inference-noise draws. For deterministic ACT, repeat-home consistency is an especially useful contract check. For Diffusion, repeat-home variation is an essential reference. Neither can be inferred merely from the marginal curves.

Do not call the conditional rate P(shift failure | home success) a general causal spatial failure probability. It selects a small, model-dependent subset and is affected by stochastic home success.

## 5. Training support and scope

The frozen audit records the same 24 training demonstration IDs across policy families.
Target location is fixed at [0.25,0.0] m in those demonstrations.
Recorded initial object positions span approximately x=[0.20438,0.29684] and y=[-0.04473,0.04802] m.

This makes target displacement outside the empirical fixed-target support. It does not prove that all shifted object states are outside support, or that a bounding box describes the joint visual/dynamical distribution. Validation membership differs by recipe.

We therefore do not need to repeat a broad speculative audit of whether these particular d24 arms share training IDs. A targeted check of remaining contract differences and expert quality is still justified.

## 6. What N9 changes about the earlier plan

Retain:
- fixed-model paired spatial evaluation;
- automatic expert generation;
- equal-budget/equal-size controls and independent collection cohorts;
- separation of optimizer replication from data replication;
- independent confirmation after development.

Revise:
- Do not treat spatial displacement as a single scalar failure boundary.
- Do not assume balanced data will win; the earlier nine-student results already caution against that.
- Do not immediately deploy the existing acquisition heuristic as a validated method.
- Do not enlarge the scan to 40 mm, more models or more directions merely to obtain stronger-looking differences.
- Do not reopen S1 to make it wait for L1.

The existing acquisition.py computes a Wilson upper endpoint for loss/home-success and uses min_anchor_success=5. That is an engineering fallback, not evidence that six home successes provide a stable ranking. Its current CLI supports paired_risk and uniform, while raw shifted-failure and randomized selection controls still need explicit implementation for a fair method comparison.

## 7. Limitations that matter to the next decision

1. Low home success: ACT15–18%, Diffusion6–19%. It limits useful deployment claims and conditional score precision, but does not invalidate fixed-model spatial-response measurement.
2. One demonstration pool and six optimizer instances, with only two ACT instances.
3. Adaptive research history and inspected reset windows. N9 is a valid completed stage, but becomes development material for any next-stage choices informed by it.
4. One rollout per condition/reset; shared batch RNG and no repeated-noise reference.
5. Only axis translations at two radii and a subset of target-only shifts; no operational threshold or continuous-region guarantee.
6. Success uses distance/yaw rather than canonical benchmark coverage; avoid unsupported external benchmark comparisons.
7. Geometry feasibility, contact dynamics, reachability and observation changes remain possible explanations. A failed policy episode is not proof that the expert or task is infeasible.
8. Historical runtime repairs and the 30-hour amendment need provenance in methods. They did not justify replacing outcomes.
9. Saved traces can diagnose contact and approach behavior, but final distance/yaw alone do not establish a causal mechanism.
10. Novelty and efficacy are unproven separately.

## 8. Literature positioning: a bounded check, not a novelty verdict

- [MimicGen](https://mimicgen.github.io/): automatic generation from demonstrations is established prior work; automatic collection alone is not the contribution.
- [DataMIL project](https://robin-lab.cs.utexas.edu/datamodels4imitation/): task-aware demonstration selection is established research. The proposed paired descriptor must be distinguished empirically and conceptually from generic selection.
- [EquiBot, PMLR](https://proceedings.mlr.press/v270/yang25a.html): symmetry-aware policy design is a relevant alternative route. Its setting cannot simply be assumed to match this two-action custom task.

These primary sources were checked during planning. They motivate controls and candidate alternatives, not a claim that the proposed heuristic is new. A dedicated novelty comparison must precede any method-paper claim.

## 9. Recommended next decision

Complete an inexpensive offline N9 transition/ranking audit first. If stochastic turnover cannot be ruled out from existing evidence, run a bounded repeated-home diagnostic. Then test a fixed-size demonstration-selection hypothesis on independently generated cohorts using one affordable policy family before expanding to Diffusion or another task.

The target is an independently supported method contribution. N9 supplies a useful baseline and hypotheses, not the method result itself.
