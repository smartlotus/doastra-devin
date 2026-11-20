# Independent Literature Review and Full Research Replanning — Complete Project Handoff

You are my external research advisor. I am a beginner using local execution AI agents to develop code, collect simulation demonstrations, train policies and run evaluations. I need you to use web search and primary research literature to help decide the scientific direction of this project.

This is a NEW, self-contained handoff. You do not need another conversation or access to my local files. Local paths below identify evidence; they are not files you can access. Do not claim to have inspected them.

The snapshot is dated 2026-09-27, Asia/Shanghai. Use your actual available web access and actual search date; do not infer your knowledge or search capability from this timestamp.

## 1. My real concern and requested outcome

We have completed substantial engineering, many diagnostics and a spatial evaluation campaign. I no longer clearly see how each new task advances a long-term scientific goal. I want a coherent research programme, not another list of experiments or an endless sequence of audits.

The practical problem that motivated the project:
A robot trained from a small number of demonstrations often works around a fixed placement. Can we improve performance when object/target locations change, without relying on human teleoperation or simply collecting unlimited demonstrations?

A possible research objective:
Improve success under spatial variation at a fixed demonstration/training budget, retain nominal-task performance, and verify the improvement on independent evidence.

This is an objective to scrutinize, not proof that we have identified a novel problem or method.

Your tasks:
1. Search the literature deeply enough to identify directly relevant prior work and the strongest competing explanations/approaches.
2. Diagnose what our existing evidence does and does not establish.
3. Recommend ONE primary research direction, with at most two meaningful alternatives.
4. Specify a finite route from the current state to a defensible scientific contribution.
5. Give an executable research plan with milestones, budgets, controls, statistical assumptions, decision rules and stopping criteria.
6. Explain which work to STOP doing because it would add little scientific information.
7. Tell us whether a credible project should instead end with the existing empirical result, if no worthwhile next contribution is justified.

Do not flatter the current project or automatically endorse the local planning agent. You may reject the proposed paired-failure method. Equally, do not dismiss descriptive empirical research merely because it does not identify a mechanism.

## 2. How to answer

Use connected, professional prose. Avoid dozens of tiny headings, one-line fragments and paraphrases of the handoff.
Write the formal research plan and execution specifications in professional English. Include a clear Chinese explanation for me and a compact Chinese decision summary at the end.

Do not disclose private internal reasoning. Provide the assessable parts of your reasoning: evidence, alternatives, assumptions, calculations and why a result would change a decision.

If the scope exceeds one response, first deliver the literature-informed scientific diagnosis and selected route, with the exact remaining deliverables. Do not imply that unfinished literature work or experimental design is complete.

Do not stop at asking for missing information. Separate essential unknowns from limitations, give bounded local-agent retrieval tasks, and develop conditional plans using the supplied facts.

## 3. Two outputs and two parallel tasks

S1: completed short-term empirical manuscript.
- Includes prior model/execution-mode/data-allocation observations and training-recipe sensitivity.
- A Nature-style STRUCTURE was used for a local manuscript. This is not submission, acceptance, endorsement or publication in Nature.
- S1 is scientifically drafted; author metadata, submission and editing are separate.
- Do not reopen S1 or insist it must wait for a new method.

L1: ongoing long-term research.
- Goal: independently establish an effective method, assess novelty separately, and understand its scope.
- PushT and CubePlace are parallel first-class tasks.
- This handoff gives detailed PushT evidence and a smaller, carefully qualified CubePlace status.
- Do not claim cross-task generalization from unrelated successes or borrow the success predicate/data contract from one task for the other.

No new generalization method has yet been established as effective and novel.

## 4. Practical constraints

- No human teleoperation is available. New demonstrations must come from a validated simulation expert or another explicitly automatic source.
- One GPU/render workload at a time; independent CPU analysis may run concurrently.
- Hardware model is not provided. Use measured timings below, not a guessed GPU.
- Proposed compute caps are planning choices, not permission to spend resources.
- No unlimited hyperparameter sweeps, new-model sweeps or unbounded expert collection.
- Existing automatic collection, policy training, result integrity, pause/resume and monitoring infrastructure can be reused.
- Control preference: BAT files for start/pause/resume; monitor strictly read-only.
- Preserve all historical records, failed attempts, frozen identities and earlier reports. Correct through dated new artifacts.
- The writable project for the local executor is C:/Users/28389/Desktop/doastraforgpt.
- C:/Users/28389/Desktop/doastra is a separate project and must not be accessed.
- Designated LeRobot dependencies under C:/Users/28389/Desktop/lerobot/so101-workspace are read-only.
- Local planning/execution agents can inspect missing details later. You must not invent them now.

## 5. Task and evaluation contract

PushT here is a CUSTOM MuJoCo/LeRobot task. The adapter imports local env_gym_ee.PushT and an XML scene, with end-effector body Fixed_Jaw. It is not automatically equivalent to canonical Push-T benchmarks.

Inspected measurement contract:
- Policy action is a two-component vector; precise physical scaling and observation modality/config details require local inspection.
- Episode limit1000 steps; recorded trace times increment by0.1 seconds.
- Success iff object-target xy distance <=0.015 m AND yaw error <=5 degrees.
- Rollout checks agreement with simulator termination.
- Initial-success episodes are excluded from valid success-rate denominators and remain explicitly accounted for.
- Coverage is a diagnostic, not the binary success predicate.
- Traces include block/target xy and yaw, end-effector position, joint state and actions.
- Existing state-pairing audits do not establish full velocity-level or bit-identical simulator state.

Execution modes:
- ACT A0: six action steps, no temporal ensembling in the inspected variant.
- ACT A2: one action step, temporal-ensemble coefficient0.01.
- A2 is an execution mode, not a separate architecture.
- Later N9 uses ACT A0 and Diffusion.
- Diffusion evaluation uses fixed batches of10 environments; completed slots remain in the batch.
- Policy inference randomness is seeded at batch level. Independent per-episode noise streams have not been established.
- Shared reset numbers do not prove matched inference noise.
- Per-episode wall_s can repeat batch wall time; never sum those rows to estimate total compute.

Spatial transforms:
- target-only: target xy = nominal target xy + delta; object initial state remains as reset.
- object-only: object xy qpos += delta.
- joint: move target and object together.
- Robot and camera remain fixed; mj_forward updates the scene.
- Joint motion preserves object-target relative geometry but changes its relation to robot/camera. It is not a coordinate transformation of the entire robot/environment.
- Target-only motion changes relative task geometry and can change initial-success eligibility.
- Geometric placement validity is not a reachability certificate.

## 6. Motivation and early evidence

The original idea concerned routing/distillation between ACT and Diffusion. Early probes seemed to favor ACT. Later evidence did not justify a general architecture-dominance conclusion.

Informal SO-ARM100 physical experience suggested sensitivity to fixed placement. This motivated spatial-generalization research; it is NOT a controlled real-robot result in the current study.

Original checkpoint local confirmation, selected conditions, reported counts out of100:
- Home: ACT A0=79, ACT A2=74, Diffusion=83.
- Target x+20mm: A0=22, A2=29, Diffusion=70.
- Joint x+20mm: A0=13, A2=35, Diffusion=63.

Those original checkpoints differ from the later low-data students. Their training provenance/recipes are not controlled by these numbers. Three registered local paired comparisons passed that analysis's Holm correction; an earlier seven-condition analysis did not find corrected significance, which was not equivalence.

Important unresolved contrast:
Original checkpoints can have much higher home success than retrained students. A bounded comparability audit could be useful. But differences between old and new training data do NOT automatically invalidate comparing one fixed student's home versus shifted performance.

## 7. Full nine-student campaign

Nine ACT students = three demonstration-selection groups (CS, random, balanced) x optimizer seeds101/202/303.
Each trained for5000 updates with checkpoint selection.
Thirteen target-position conditions x100 resets x2 execution modes(A0/A2).
23,400 attempted observations;23,112 valid;288 initial-success exclusions.

A0 had higher13-condition macro success in seven of nine models. Random303 and balanced303 favored A2.
Descriptive aggregates: A0=2133/11556; A2=1591/11556.
These are not thousands of independent trained models.

Historical category mean success percentages:
A0/CS: home33.33, interpolation28.89, training-position category19.35, extrapolation7.94.
A0/random:28.91,23.60,19.69,10.96.
A0/balanced:26.19,21.54,15.67,10.71.
A2/CS:23.81,20.77,14.41,6.70.
A2/random:22.79,17.78,13.83,8.78.
A2/balanced:16.67,15.21,12.65,8.61.

Do not infer the CS algorithm from its label. Exact historical category membership must be checked before reusing those summaries.
Balanced allocation did not consistently outperform random; apparent extrapolation benefits could trade off home performance.
Selected checkpoints: five at3000 updates, two at4000, two at2000. Selected is not final.

## 8. N1–N7: why so much diagnostic work occurred

- N1: checked the original ACT contract; no defect found within the checked scope. Not a proof that every later pipeline component is correct.
- N2: selected versus final checkpoints, nine models xfive conditions xtwenty resets;1800 attempts,1782 valid. Final improved six models and worsened three. Across45 retrospective cell tests, minimum raw p=.03125; all Holm values1.
- N3: two home demonstrations, two ACT seeds,1000 updates; final5/39 and3/39 from zero initially. Lower training loss did not establish reliable task acquisition.
- N4: three disjoint two-demo subsets of one pool xtwo optimizer seeds; final pairs(1/40,2/40),(2/40,0/40),(2/40,0/40). These are not independent data-generation cohorts.
- N5: nested2/4/8/24-demo ACT doses, seeds3101/3102,1000 updates. Final successes per37 valid: d2=(2,3), d4=(3,3), d8=(6,8), d24=(6,4). No monotonic dose improvement established.
- N6A: ACT coverage/count arms tgt5s20 demos, tgt5f40, cov1352. Seven-condition aggregate successes across two seeds: (20/83,13/83),(11/83,14/83),(18/83,20/83). Coverage, count and home density confounded.
- N6C: batch evaluator development. Some early d8/d24 results straddle a batch-shape fix; later verified B10 runs are the relevant evidence.
- N6D: Diffusion1000-step reference on86000–86149,148 valid/cell; d8=(8,7), d24=(4,4), seeds4201/4202.
- N6E: ACT on a DIFFERENT window87000–87149,149 valid; d8=(19,17),d24=(37,38). Not paired with N6D.
- N6F: Diffusion d24 at4000 updates plus stretched cosine schedule;6/148 and18/148. Against N6D gains/losses5/3 and15/1, raw p=.7265625 and.0005188.
- N7: existing ACT checkpoints reevaluated on86000–86149. A0 d8=(22/148,19/148),d24=(35/148,39/148). Frozen fixed-checkpoint families favored ACT under their protocol. Both equal-update ACT1000/DP1000 and unequal-update ACT1000/DP4000 comparisons existed. Normalization, observation history, horizon and recipe differences prevent architecture-only attribution.

Window86000–86149 is a reused development window.

## 9. N8: recipe sensitivity

All below use d24 and148 jointly valid resets.

Old seeds4201/4202:
D=(1000 updates,cosine denominator1000):4,4 successes.
S=(1000 updates,cosine denominator4000):9,5.
F=(4000 updates,cosine denominator4000):6,18.

S-D=+3.38,+0.68pp.
F-S=-2.03,+8.78pp.
F-D=+1.35,+9.46pp.
The telescoping identity is arithmetic, not mediation. Two seeds do not identify a universal scheduling mechanism.

N8B four NEW seeds:

| Seed | 1000-step successes | 4000-step successes | Gain/loss | Change pp | Holm p, four comparisons |
|---|---:|---:|---:|---:|---:|
|4301|6/148|13/148|10/3|+4.73|.09228515625|
|4302|4/148|21/148|19/2|+11.49|.000663757324|
|4303|4/148|18/148|16/2|+9.46|.002624511719|
|4304|5/148|27/148|24/2|+14.86|.00004196167|

Mean3.21%->13.34%; all four point estimates improve, three fixed-model tests pass Holm alpha.05.
Updates and schedule change together; call it a recipe effect.
Four training-seed pairs are not592 independent training replicates.
The low absolute success remains a limitation.

A supplementary sixteen-comparison cross-seed matrix was frozen before N8B outcomes, with two families ofeight. Do not append comparisons or call its pairings sixteen independent replications.

Historical statistical defects were corrected: paired SE scaling, independent-binomial power used for paired data, interval-coverage labelling, a power-argument misbinding, output collisions and provenance/report inconsistencies.
Current N8 evidence is the corrected v2 package, not every historical report.
Initial-state pose comparisons were sampled12/148 per cell, not exhaustive full-state replay.

## 10. N9 IS NOW COMPLETE — do not recommend waiting for it or launching it

Formal run:
runs/n9_spatial_response_5703c375964a
Final evidence:
reports/n9_spatial_response_5703c375964a/final/

Completed2026-09-27:
- 78/78 cells PASS.
- 7800 attempted episodes.
-24 initial-success exclusions;7776 valid observations.
- No missing/failed or technical-failure cells in the final report.
- Local reviewer independently reconciled all7800 episode JSON rows against the success tables, including unique reset counts.
- All15991 listed input hashes and all listed output hashes matched.
- This proves file/numerical consistency, not a physics replay or universal validity.
- Accumulated runtime60.85 active hours. Original cap72h; operational repair later added30h to102h without resetting used time.

Models:
ACT A0 d24 seeds3101/3102 at1000 updates.
Diffusion d24 seeds4301–4304 at4000 updates.
Same24 training demonstration IDs across families; validation membership differs by recipe.

Training-support audit:
Target fixed at[.25,0]m.
Recorded object initial xy ranges approximately x=[.20438,.29684],y=[-.04473,.04802]m.
These bounding ranges are not a joint-density estimate or reachability proof.
A shifted target is outside empirical fixed-target support; not every shifted object is automatically outside object support.

Window91000–91099,100 attempted resets per model/condition.
All six models share each intended reset.
There is only one policy realization per condition/reset.
N9 becomes development evidence for any later method/condition choice informed by its outcomes.

Conditions: home; joint x/y at-20,-10,+10,+20mm; target-only x/y at-20,+20mm.
No object-only, diagonal, rotation or40mm conditions.

### Complete N9 marginal success table

Column order:
ACT3101, ACT3102, DP4301, DP4302, DP4303, DP4304.

|Condition|Valid per model|Success counts, in column order|
|---|---:|---|
|home|100|15,18,6,8,14,19|
|joint_x_m020|100|12,18,5,9,9,12|
|joint_x_m010|100|13,16,6,17,14,20|
|joint_x_p010|100|14,12,8,6,11,11|
|joint_x_p020|100|11,10,5,5,6,6|
|joint_y_m020|100|19,18,6,7,9,11|
|joint_y_m010|100|16,18,10,11,8,10|
|joint_y_p010|100|11,12,9,8,15,16|
|joint_y_p020|100|13,11,10,10,10,15|
|target_x_m020|99|20,13,4,6,9,12|
|target_x_p020|98|11,15,7,7,5,5|
|target_y_m020|99|7,6,4,7,6,5|
|target_y_p020|100|15,13,15,10,13,16|

Home family means: ACT16.50%;Diffusion11.75%.
Joint x+20 family means: ACT10.50%;Diffusion5.50%.
Joint y-20: ACT18.50%;Diffusion8.25%.
Target y-20: ACT6.57%;Diffusion5.56%.

All six models decline under joint x+20. This was noticed after outcomes; it is not a new preregistered significance claim.

### Per-model radius means and uncertainty

Mean of four signed-axis JOINT paired differences, shifted minus home:
ACT3101:10mm=-1.50pp,20mm=-1.25pp.
ACT3102:-3.50,-3.75.
DP4301:+2.25,+.50.
DP4302:+2.50,-.25.
DP4303:-2.00,-5.50.
DP4304:-4.75,-8.00.

Approximate block-bootstrap95% intervals:
ACT3101:10mm[-8.50,+4.25],20mm[-7.25,+3.25].
ACT3102:10mm[-10.76,+2.50],20mm[-9.75,+1.00].
DP4301:10mm[-.25,+4.50],20mm[-2.25,+3.25].
DP4302:10mm[-.25,+5.75],20mm[-4.00,+3.25].
DP4303:10mm[-8.00,+2.75],20mm[-11.50,+.50].
DP4304:10mm[-13.25,+2.75],20mm[-16.00,-.75].

Ten reset blocks,10000 bootstrap draws, keeping home/directions together.
Not simultaneous intervals; no confirmatory p-value family or practical success threshold was registered.
Lower-home models have less room to lose success. Smaller negative deltas do not automatically mean better robustness.

### Success turnover: a potentially useful, unvalidated lead

ACT3101,target y+20:
15 home successes,15 shifted successes;11 gains,11 losses,only4 retained successes.

ACT3102,joint y-20:
18->18;10 gains,10 losses,8 retained successes.

DP4302,joint x-10:
8->17;13 gains,4 losses,4 retained successes.

Joint x+20 losses/gains:
ACT3101:loss10,gain6,home15.
ACT3102:loss14,gain6,home18.
DP4301:loss5,gain4,home6.
DP4302:loss7,gain4,home8.
DP4303:loss10,gain2,home14.
DP4304:loss16,gain3,home19.

Hence stable marginal success can conceal very different solved resets.
But turnover can include inference randomness and hidden state differences. It is not automatically spatial-causal failure.
P(shift failure | observed home success) conditions on a small, model-dependent, potentially stochastic subset.
Target-only effects require jointly valid eligibility sets; subtracting two marginal rates with different exclusions is not the same estimand.

## 11. What has and has not advanced scientifically

Completed:
- Automatic expert/data infrastructure and training/evaluation pipeline.
- Empirical evidence of recipe sensitivity.
- A complete finite-grid spatial baseline.
- A short-term empirical manuscript.

Not established:
- A method that improves spatial generalization.
- A universal failure boundary.
- An architecture-only ranking.
- A causal explanation of all failures.
- A novel contribution relative to prior work.
- Independent data-cohort confirmation of a candidate method.

Low home performance limits interpretation, but does not make same-checkpoint spatial response unmeasurable.
Differences between original pretrained models and low-data students limit cross-model attribution, not automatically within-model spatial comparisons.
Descriptive studies can have value; their contribution must be assessed rather than rejected merely for lacking mechanism identification.

## 12. Existing candidate method and code

research/generalization/ contains offline preparation:
contracts.py: identities/splits/cohort checks.
acquisition.py: paired-risk and uniform allocation.
adapters.py: attempted-data import, source-quality checks, train-only normalization and ACT-compatible preparation.
analysis.py: paired outcomes and optimizer averages within cohort.
cli.py: write-once, project-contained offline commands.
This is not a proven method or a completed end-to-end collection/train/eval pipeline for the new study.

Current paired-risk heuristic:
For a shifted condition, take jointly valid home/shift pairs.
h = number of observed home successes.
l = home-success/shift-failure count.
g = home-failure/shift-success count.
Rank using a Wilson upper endpoint for l/h when h>=5; otherwise fallback.
Reserve a home quota and a minimum exploration quota, then allocate by risk adjusted for existing quota.

The h>=5 guard is engineering, not a scientific adequacy threshold.
Wilson ranking is heuristic under batch dependence.
No student improvement from this rule has been demonstrated.
Ordinary shifted-failure and genuinely randomized selection controls require explicit implementation.
Different policy seeds and directions can produce unstable ranks.

This candidate is OPTIONAL. Search for prior art and compare it against simpler or more promising routes before recommending investment.

## 13. Current local post-N9 proposal — critically review it

P0: zero-GPU offline transition, score-rank stability and bounded trace diagnostic.
P1: if necessary, two new home inference realizations for the first40 N9 resets on all six checkpoints:
6x40x2=480 new episodes, using deliberately reused DEVELOPMENT resets.
Estimate3.27 active hours; proposed cap5h.
Purpose: quantify turnover without spatial change, not establish competence or independent confirmation.
Repeat/noise IDs must enter new job identities. Never replace N9 records.

P2 draft selection study:
- ACT A0 first for evaluation cost, not claimed architecture superiority.
- Three independently generated expert cohorts.
- Candidate pool per cohort: home and four joint20mm directions,16 expert attempts per condition =80 attempts.
- Require at least8 qualifying distinct demos per condition; no hidden refill or discarded bad cohort.
- Every method trains on24 demos:8 home+16 shifted.
- Arms: balanced, ordinary shifted-failure selection, paired-risk selection.
- Two optimizer seeds per cohort/arm =18 trained models.
- Fixed5000-update recipe and final checkpoint.
- Home+four trained joint20mm conditions,60 fresh resets each =5400 policy evaluations.
- Evaluation alone about9.47h; proposed complete pilot cap40h after measured training/collection preflight.
- Same candidate pool across arms, independent pools across cohorts. Charge common pool generation consistently.
- This is a data-SELECTION pilot, not proof of online active acquisition efficiency.
- Evaluation at trained displacement levels is new-reset generalization within that spatial support, not unseen-position extrapolation.

Proposed exploratory advance rule:
Mean shifted improvement over balanced>=5pp;positive in>=2/3cohorts;mean home loss<=5pp;not worse than raw-failure selection.
These are pragmatic choices, not statistical significance, deployment criteria or validated universal thresholds. You should assess/revise them BEFORE new outcomes.

P3: independent confirmation only after a useful candidate; new cohorts and unseen windows, one frozen comparison, precision-based sample-size planning, held-out geometry if making extrapolation claims.

Do not assume this proposal is optimal because it is written down. In particular:
- Does the score add information beyond raw failure?
- Is repeated-home calibration worth its cost?
- Are fixed-coordinate selection and relational/equivariant representation better alternatives?
- Does the pool design confound chosen data with filtering/normalization?
- Is eighteen models justified, or can a more decisive test be cheaper?
- What evidence would falsify the distinctive paired-risk hypothesis?

## 14. Parallel CubePlace status — limited evidence, corrected claims

The separate branch uses a different manipulation/action/success contract. Do not copy PushT's2D thresholds or source data.

Latest local index inspected2026-09-27 reports an H8 adjudication:
- primary_endpoint_met=false;preregistered_target_not_met.
- Six candidate attempts:one infrastructure exit,three screened out,two delivered.
- Full-task successes0/8.
- Candidate pool exhausted.
- Earlier claims of a passed main gate/L1-C achievement were formally withdrawn; old files preserved.
- Diagnosed failures across the two delivered models include released_off_target4/8,with release distances23.4–35.4mm against18mm tolerance;never_grasped3/8.
- This is heterogeneous failure, not one proven root cause.

Unexecuted A1 proposal: oversample lower/release phase frames, with separate new data/sampling contract and driver.
Known issues: old frozen driver invoked diagnostics incorrectly; a new driver must call them correctly and check verdict consistency. Frame-level phase manifests still require development.

This is an index-level summary, not a fresh raw-data audit by this handoff author. Do not count CubePlace as positive cross-task method evidence. Do not steer its existing executor or launch it based on this prompt.

For programme planning, decide whether the two tasks should share a hypothesis or remain separate until each has sufficient task-learning evidence. Cross-task scope is desirable only if scientifically and computationally justified.

## 15. Literature search requirements

Actually search; do not simply list ACT and Diffusion Policy papers.

Search questions:
A. What work already addresses spatial translation, relative-coordinate representations, equivariance and object-centric policies in imitation learning?
B. What work selects demonstrations, actively collects data or uses policy failures/recoveries under a limited budget?
C. What work studies synthetic-demonstration quality, coverage and selection bias?
D. What evaluation methods distinguish fixed-policy spatial response, inference variability, optimizer variability and data-cohort variability?
E. What closest work would make our proposed method redundant, or provide a stronger baseline/implementation to reuse?

Candidate starting points, not verified endorsements:
MimicGen;DataMIL;Equivariant Diffusion Policy;EquiBot;ET-SEED;active imitation/recovery data collection;robomimic's demonstration-quality study.
Disambiguate names and verify actual contributions. Do not assume a method is comparable solely because a title contains generalization or diffusion.

Use primary papers, official repositories, official conference proceedings and author project pages.
For the closest work, inspect methodology/experiments beyond the abstract where accessible.
Return a focused evidence map, preferably8–12 genuinely relevant works rather than an inflated bibliography. Read the3–5 closest deeply enough to identify overlap and differences. If there are fewer directly relevant papers, report fewer rather than padding.

For each source:
- Verified title/authors/year/venue or preprint status and direct link.
- What it actually does.
- Observation/action/task assumptions relevant to transfer.
- What claim or design choice in this project it informs.
- What can be reused.
- What remains untested/different.
- Whether comparison is necessary for a novelty or effectiveness claim.

Separate publication year, conference year and version date when they differ.
Do not use search-result timestamps to infer publication dates.
Do not call something absent from the literature after a shallow search. Record queries, scope and unresolved coverage.
If browsing is unavailable or a full text inaccessible, say so and limit the associated conclusion.

## 16. Required deliverable

Produce a self-contained document I can save as:
L1_RESEARCH_PROGRAM_AFTER_N9_WEB_REVIEW.md

The document must include:

A. Executive decision
One primary research question, one recommended route, why now, and what NOT to do next.
Explain the scientific contribution we are trying to earn, not just the desired project outcome.

B. Evidence diagnosis
A claim table distinguishing observation, supported conditional interpretation, hypothesis and unsupported claim.
Explicitly handle low home success, nonmonotone/directional N9 behavior, success turnover, shared data and the corrected CubePlace result.

C. Literature and opportunity
An evidence-grounded map of nearest work.
Classify prospective contribution as method, diagnostic/evaluation methodology, empirical finding or infrastructure.
State where novelty is unresolved or likely weak.

D. Research alternatives and selection
Compare at most three realistic routes, for example data selection/acquisition, relational representation/equivariance, or a tightly scoped diagnostic/calibration study.
For each: identifiable question, necessary evidence, cost, failure risk, value of a negative result.
Recommend one; do not leave me with a menu and no decision.

E. A finite experimental programme
For every stage specify:
- Hypothesis and what would falsify it.
- Inputs and intervention.
- Baselines and ablations.
- Demonstration counts versus attempted-generation costs.
- Independent data cohorts versus optimizer runs versus rollout repeats.
- Development/validation/confirmation split and spatial support.
- Primary estimand, denominator/eligibility, uncertainty and multiplicity.
- Checkpoint selection and normalization rules.
- Sample-size/precision reasoning with explicit assumptions.
- Proposed compute cap, stage dependency and stopping/advance rule.
- Positive, negative and mixed-result interpretation.
- Concrete scientific artifact to deliver.

Every experiment must answer: “What decision would change after seeing this result?”
Do not make high home success an undefined prerequisite.
Do not use "stable", "sufficient", "clear gain" or "adequate competence" as unquantified stop/go rules.
Do not generate more samples until a favorable threshold is crossed without a valid sequential design.
Do not require every unknown to be resolved before any progress.

F. Execution-agent handoff
Task IDs, roles, input artifact types, planned code/config/report paths, tests, dependencies, acceptance evidence and clear launch boundaries.
Reuse existing infrastructure. No new orchestration framework is needed.
Distinguish implemented, tested, executed and scientifically supported states.

G. Publication and stopping strategy
What the existing S1/N9 evidence can honestly support.
What a separate L1 methods paper would still require.
What minimum result would justify writing, what would justify another experiment, and what would justify ending/pivoting.
No acceptance guarantees or target-journal prestige assumptions.

H. Chinese explanation and compact return note
Explain to me:
“我们到底在研究什么？接下来每一步为什么接近目标？哪一个结果算真正的方法进展？”
End with a compact decision note for the local planning agent, including accepted/rejected parts of the current plan and missing evidence that is genuinely blocking.

## 17. Nonnegotiable reasoning checks

- Fixed-checkpoint comparison is not architecture-wide causation.
- Same-policy home/shift comparison is not invalid just because original and student models had different training data.
- Low home performance creates precision/floor/interpretation limits, not an automatic ban on spatial measurement.
- More observed episodes are not more independent trained models or data cohorts.
- Equal marginal success can hide turnover, but turnover is not automatically spatial-causal evidence.
- Subtracting home success does not automatically remove task difficulty or learning-quality confounds.
- Bounds on empirical training coordinates do not characterize the full data distribution.
- Observed failure does not prove unreachability.
- Engineering PASS does not establish effectiveness, novelty or publication.
- Auditing covariate differences can identify incomparability, but does not itself establish causal explanations.
- Descriptive research can be useful; assess its contribution rather than insisting every paper must be mechanistic.
- Do not treat an unverified literature claim as a reason to abandon or launch a study.
- All new experiments remain proposals until locally authorized.

Please begin with actual literature-informed investigation and then deliver the programme. Do not merely reformat this handoff or recycle your first intuitive recommendation.
