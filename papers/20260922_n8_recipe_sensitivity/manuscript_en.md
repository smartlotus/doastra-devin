# Training-Recipe Sensitivity of Low Home Success in a Diffusion Policy on a Fixed 24-Demonstration Push-T Pool

**Manuscript status:** complete for the evidence it holds. Every number in this paper is read from the
accepted evidence package `reports/post_n8_closure_v2_20260921` by `make_artifacts.py`, and
`verify_manuscript.py` re-derives each quoted figure from `evidence/numbers.json` and fails if prose
and data disagree. **No N9 result is reported here, projected here, or implied here**: the spatial
response study described in Section 7 has an implemented runner and has not been run.

---

## Abstract

A diffusion policy trained on a fixed 24-demonstration Push-T pool reaches a mean closed-loop home
success of 3.21 % at 1,000 optimisation updates. Extending the same four newly trained optimiser seeds
to 4,000 updates — which changes the update count and the cosine decay denominator together — raises
the mean to 13.34 %, a 4.16-fold ratio, with all four point estimates improving. On 148 jointly valid
reset pairs per seed, exact two-sided McNemar tests corrected within the declared four-member Holm
family reject for three seeds (Holm *p* = 0.000664, 0.002625, 0.0000420) and do not reject for the
fourth (*p* = 0.0923). Home success of these checkpoints is therefore recipe-sensitive, and low success
cannot be treated as an immutable property of the architecture. The result does not isolate gradient
steps from the schedule, does not rank architectures, and does not approach an operationally useful
policy: 13.34 % absolute success on a reused development window is not a deployment capability.

**Keywords:** imitation learning, diffusion policy, Push-T, training schedule, paired evaluation,
multiplicity correction.

## 1. Introduction and question

Reported success rates for small behavioural-cloning policies on planar manipulation tasks are often
read as properties of the model family being compared. Where the comparison is run on one fixed
demonstration pool with one evaluation protocol, the reading is tempting and usually wrong: the
optimisation length, the learning-rate schedule, the normalisation contract and the action horizon all
travel with the family label, and a low number can be produced or relieved by several of them without
touching the architecture.

This study asks one narrow question about one narrow failure mode. A diffusion policy trained on a
24-demonstration Push-T pool reaches a few per cent success in the home condition — the nominal task
geometry, robot and camera fixed. Is that low number a property of the architecture, or does it move
when the training recipe moves? The question is answerable without any new data: train the same pool
under a longer recipe for several fresh optimiser seeds, and compare each seed against itself at the
shorter recipe on the same resets.

Three claims are separated throughout, because collapsing them is the main risk in this literature:
an *observed* paired difference, a *statistical* rejection of the null that the two cells agree on the
matched resets, and an *attribution* of the difference to one changed factor. The first two are
reported. The third is explicitly not available, because the intervention changes two coupled
parameters at once.

## 2. Data, models and evaluation protocol

**Demonstrations.** A frozen 24-demonstration arm, `d24`, drawn as a registered member split of a
group-b bundle qualified earlier in the project. The bundle, its dataset hash and the frozen member
split are hashed in the package's provenance file; the same split is used by every cell here, so the
demonstration pool is not a confound between the compared cells.

**Policies.** Diffusion policies (DDPM action head, 100 noise steps, batched inference at B = 10
concurrent environments) trained for two recipe lengths: 1,000 updates with the cosine denominator set
to 1,000, and 4,000 updates with the denominator set to 4,000. Four optimiser seeds, 4301–4304, are
trained at both lengths, giving eight checkpoints and four within-seed pairs. Two earlier seeds, 4201
and 4202, carry a third recipe — 1,000 updates against a 4,000 cosine denominator — used in Section 5
to separate the schedule from the update count.

**Evaluation.** Every cell runs the `home` condition on the shared reset window 86000–86149: 150
planned episodes, 1,000-step limit, one rollout per reset. The success predicate is distance
≤ 0.015 m and yaw error ≤ 5°, which is the predicate the simulator itself terminates on; the rollout
compares its recomputed predicate against the environment's termination flag at every step and raises
if they disagree. A reset whose *initial* state already satisfies the predicate is excluded: 148 of 150
resets are valid in every cell, and the two excluded resets are the same pair, 86037 and 86105, in all
ten cells — the expected consequence of a reset seed that fixes the initial block and target pose
before any action is taken. Exclusions are recorded per cell rather than summarised away.

**Pairing and statistics.** Pairs are formed on the environment reset seed; only resets invalid in
either cell are dropped, so each within-seed contrast has 148 pairs. The estimand is the paired risk
difference, reported with a Wald interval from the *n*−1 sample-variance standard error of the paired
difference and, separately, a conservative Clopper–Pearson endpoint interval combined across the two
discordant cells by a union bound. The test is exact two-sided McNemar over the discordant counts,
Holm-corrected within the declared family of the four planned seeds. Precision is reported as a
sensitivity table over assumed reverse-discordance rates under the trinomial matched-pair model; it is
computed after the outcomes were seen, so it describes the design and cannot certify a null result.

## 3. Primary result

| Optimiser seed | 1,000 updates | 4,000 updates | Difference (pp) | Gain / loss | Exact *p* | Holm *p* |
|---|---:|---:|---:|---:|---:|---:|
| 4301 | 6/148 (4.05 %) | 13/148 (8.78 %) | +4.73 | 10 / 3 | 0.0923 | 0.0923 |
| 4302 | 4/148 (2.70 %) | 21/148 (14.19 %) | +11.49 | 19 / 2 | 0.000221 | 0.000664 |
| 4303 | 4/148 (2.70 %) | 18/148 (12.16 %) | +9.46 | 16 / 2 | 0.00131 | 0.00262 |
| 4304 | 5/148 (3.38 %) | 27/148 (18.24 %) | +14.86 | 24 / 2 | 0.0000105 | 0.0000420 |

All four estimates improve; three of four survive the four-member Holm correction at α = 0.05 and seed
4301 does not, and it is reported beside the others rather than dropped. The descriptive mean rises
from 3.21 % to 13.34 % (+10.14 pp; ratio of means 4.16). Figure 1 shows the paired movement with
Wilson intervals on each marginal rate; Figure 2 shows the four models and their descriptive mean.

![Figure 1](figures/fig1_paired_seed_effect.png)
**Figure 1.** Paired home success for the four new optimiser seeds, 1,000 updates (blue) against 4,000
updates (orange), on the same arm, demonstration pool, condition and reset window. Points are marginal
rates over 148 valid resets; bars are Wilson 95 % intervals conditional on episode independence. The
right-hand column gives the Holm-adjusted exact McNemar *p* for that seed and the discordant gain/loss
counts. Seed 4301 is reported as not resolved, not as unchanged.

![Figure 2](figures/fig2_family_mean.png)
**Figure 2.** The same result as a family summary. Grey lines connect each model to itself; the dashed
red segment joins the two descriptive means. The four points are four trained models, not four
independent samples from a model population, and no pooled interval is offered as such.

**What the intervention changed.** The longer recipe alters the update count and the cosine decay
denominator together (1,000 → 4,000 for both). The claim licensed by Section 3 is therefore that *this
recipe* improves success on *this* pool and window, for these four models. Attributing the gain to
gradient steps alone would require holding the schedule fixed, which the primary contrast does not.

## 4. What this changes about the architecture reading

The motivation for the study was a specific worry: that a few per cent home success might be what this
architecture does on this task. Four newly trained models answer that worry in the negative — success
moves by a factor of four under a longer recipe, so the low number is not an architectural constant on
this data. Two earlier observations that rested on a single seed no longer rest on one seed.

What the same evidence does not settle is the comparison with the ACT policies evaluated under this
project's earlier stages. That comparison was frozen before its outcomes existed and registers twelve
comparisons in two families: eight at *equal* update counts (ACT 1,000 against diffusion 1,000, on both
an 8-demonstration and a 24-demonstration arm) and four at *unequal* counts (ACT 1,000 against
diffusion 4,000 with a different cosine denominator). Equal update counts in the first family remove
one confound and leave the others: architecture, normalisation, observation history, action horizon and
recipe remain confounded across the two policy families, and the new seeds were deliberately not
appended to a family frozen before they existed. Architecture isolation is therefore unresolved, and
this paper does not claim to have resolved it.

## 5. Separating the schedule from the extra updates

At the two earlier seeds the intervention was decomposed into three linked cells — D (1,000 updates,
denominator 1,000), S (1,000 updates, denominator 4,000) and F (4,000 updates, denominator 4,000) — so
that S − D isolates the schedule at fixed update count and F − S isolates the updates at fixed
denominator.

| Seed | Schedule only, D → S | Updates only, S → F | Both, D → F |
|---|---|---|---|
| 4201 | +3.38 pp, *p* = 0.227 | −2.03 pp, *p* = 0.581 | +1.35 pp, *p* = 0.727 |
| 4202 | +0.68 pp, *p* = 1.0 | +8.78 pp, *p* = 0.00235 (Holm 0.0047) | +9.46 pp, *p* = 0.000519 (Holm 0.00104) |

On a common valid set the identity F − D = (S − D) + (F − S) holds arithmetically. It is not causal
mediation and does not establish identical intermediate training histories. The decomposition is
heterogeneous at *n* = 2: at seed 4201 the schedule moved more than the extra updates did, and at seed
4202 the opposite. Figure 4 shows the six paired differences with their exact *p* values.

![Figure 4](figures/fig4_schedule_vs_updates.png)
**Figure 4.** The D/S/F decomposition at the two original seeds. Bars are paired risk differences in
percentage points with exact McNemar *p* above each. The two seeds order the two components
differently, which is why the four-seed result in Section 3, not this table, carries the primary
evidence.

Two readings follow. The four-seed contrast in Section 3 is the primary evidence because it has four
independently trained models rather than two. And the question "schedule or gradient steps?" is
*unresolved* rather than answered: S − D shows no clear effect at two seeds, but two seeds with
intervals that include material gains cannot exclude one.

## 6. A frozen supplementary matrix, read as heterogeneity

Sixteen cross-seed comparisons against previously committed cells were frozen on
2026-09-20T16:54:28+08:00, before any evaluation record of the new replication existed, and are
reported as a supplementary heterogeneity analysis with Holm applied inside each declared family of
eight. Figure 3 plots all sixteen with their Wald intervals.

![Figure 3](figures/fig3_supplementary_matrix.png)
**Figure 3.** The frozen supplementary matrix. Rows are paired differences between a newly trained
replicate cell and a committed cell of the same update count, grouped by the two frozen families.
Green rows survive Holm within their family of eight; grey rows do not. The dotted line is zero.

In `new_1000_vs_n6d_1000`, every difference lies between 0.00 and +1.35 pp and none is significant
after Holm. **No difference was detected at the available precision; equivalence was not tested and is
not claimed.** That distinction matters here, because the same four seeds move by up to 14.86 pp when
the recipe lengthens — two models trained under one recipe from different seeds need not perform
alike, so sameness is not the expected outcome of a different-seed comparison either.

In `new_4000_vs_n6f_4000`, differences range from −3.38 pp to +14.19 pp with mean +5.2 pp and three
comparisons surviving Holm. The sign depends on which committed cell is used as the partner, so the
honest reading is heterogeneous positive evidence around a recipe effect — not eight independent
replications and not a uniform shift.

## 7. Next study, stated as designed rather than as done

The result above motivates a different question, which is not a question about training: for each
frozen checkpoint, how does closed-loop success change when target and object are translated away from
the nominal geometry with robot and camera fixed? A 78-cell matrix (13 conditions × 6 existing
checkpoints × 100 fresh resets, 7,800 attempted episodes) has been specified, its runner implemented,
and its reset-level contract verified on the simulator without any policy in the loop: joint
translations move target and block by exactly the requested offset and preserve their relative pose,
target-only translations leave block, robot and coverage untouched, and a shifted → home → shifted
sequence restores the persistent model body position as well as the generalised coordinates.

**No policy rollout of that study has been run, and this paper contains no result from it.** Its
budget, gates and refusal conditions are recorded in the project's N9 documents, and the freeze that
precedes any launch is written to refuse while a prerequisite gate is unmet.

## 8. Limitations

1. **A reused development window.** 86000–86149 has served the whole N6–N8 line; it is a development
   window, not untouched prospective confirmation.
2. **Four trained models.** The 592 valid episode pairs contributed by seeds 4301–4304 are not 592
   independent training replicates, and no model-population interval is claimed.
3. **Sampled initial-state verification.** The paired initial-state audit compares recorded block,
   target and end-effector poses for 12 of 148 matched pairs per cell (all identical). Traces record
   poses, not velocities, so bit-identical simulator state is not established and the comparison is
   sampled rather than exhaustive.
4. **Policy noise stream not replay-verified.** Under the documented per-batch seeding rule the two
   cells' streams coincide unless episode length changes the call ordering; neither correspondence nor
   difference has been demonstrated. A replay of one matched batch group would provide sampled
   correspondence evidence for that group only.
5. **Saved but unevaluated intermediate checkpoints.** The 4,000-update recipe saves
   `step_000000`, `step_002000` and `step_004000` for all four seeds; every evaluation cell names
   `step_004000`. The trajectory between the two recipe lengths is therefore unmeasured, while part of
   the artefact needed to measure it already exists on disk.
6. **Records audit, not replay.** All 1,500 committed episodes were re-opened and their job identity,
   record metadata, trace checksums and array shapes re-derived, and plan membership reconciled against
   the frozen configuration, the run terminals and the directories on disk. That establishes internal
   consistency of the evidence; it does not re-derive what the simulator would produce again.
7. **No operational threshold.** 13.34 % absolute success is reported without a practical-success
   criterion, because none has been justified for these models. No ratio to a baseline is used as a
   primary endpoint, since the baseline may be near zero.
8. **Simulation only.** Every episode is the home condition in a MuJoCo Push-T environment. No spatial
   robustness and no real-robot transfer is measured here.

## 9. Data and code availability

Experiment configurations, per-cell gates, episode records with trace checksums, the paired audits, the
frozen supplementary matrix, the exclusion ledger and the integrity receipt are held in
`reports/post_n8_closure_v2_20260921` inside the project repository, indexed by that package's
`INDEX.md`. The superseded wording of the first edition of that package is retained unaltered in
`reports/post_n8_closure_20260921`, and `CORRECTIONS.md` in the revision lists each replaced sentence
with the evidence that required replacing it. Figures and every quoted value in this paper are
regenerated from that package by `make_artifacts.py`; `verify_manuscript.py` checks the manuscript
against them.

## 10. Interpretation

A low success rate measured once, on one recipe, is a measurement of that recipe. Four independently
trained models moved by a factor of four under a longer coupled schedule on an unchanged demonstration
pool, which is enough to retire an architectural reading of that number and not enough to rank
architectures, isolate gradient steps, or approach a usable policy. The remaining questions are
separable and were separated here on purpose: what the schedule contributes is unresolved at two seeds;
what the geometry contributes is unmeasured and has a runner waiting for authorisation; and what a
practical success threshold should be has not been justified by any number in this paper.

---

### References

`references.bib` lists the works whose methods or task family this paper uses: the two policy families,
the Push-T task line, and the paired-binary machinery (exact McNemar, Holm step-down, Wilson interval,
Clopper–Pearson endpoints). **Its volume and page fields were transcribed from this project's earlier
manuscripts and have not been re-checked against the publishers; every entry must be verified before
submission, and any entry the text does not actually rely on should be removed rather than kept for
appearance.** Earlier stages of this project's own evidence line — the expert-data qualification, the
nine-student matrix, and the N6/N7 dose and budget comparisons — are cited by their package paths in
Section 9 rather than as external work, because they are this project's own records.
