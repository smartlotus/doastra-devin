# Training-time image translation does not reach the registered spatial-shift endpoint in a corrected ACT pilot on PushT

**Artifact type:** empirical pilot report with an integrated technical audit.
**Status:** closed negative *investment* decision at a pre-specified budget. Not an efficacy result, not
a method claim, not a submission-ready manuscript.
**Run identity:** `80de56e3de9b7afb4ecbdf94dc5f34bc21018fa6da9eacdcff2ccd817e793752` (short
`80de56e3de9b`), directory `runs/l1_visual_shift_80de56e3de9b`.
**Evidence package:** `reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r2/` (this file's every
number is reproduced from the tables bound in `SOURCE_HASHES.json`).

---

## Abstract

A previously audited defect caused an ACT policy's training loop to consume observations that had not
passed through the same normalization contract used at deployment, driving the learner to near-chance
behaviour on a PushT variant. After repairing the training-side contract only — deployment was already
correct — we re-ran a pre-registered two-arm pilot on one historical demonstration pool: control (C)
versus training-time image translation augmentation (T), three optimizer seed pairs, 5,000 updates per
model, 30 evaluation cells, 3,000 rollouts. The repair restored learnability: 767 of 2,980 eligible
resets succeeded, against 12 of 2,980 under the defective contract. The registered endpoint — the
macro-averaged success-rate difference on four shifted evaluation conditions — was **+2.3552 percentage
points** (descriptive three-pair interval [−2.36, +7.07] pp), below the pre-specified **+5 pp**
investment threshold, so the frozen decision procedure returns
`NOT_WORTH_REPLICATION_AT_THIS_BUDGET`. Home-task gain was larger (+9.7306 pp, interval [+5.92, +13.54])
and exceeded the shifted gain in every seed pair. The shifted effect was not uniform across the four
registered directions (mean x−20 mm: **−3.684 pp**). We state the conclusion narrowly: at 7.36 h of
measured active GPU time and three learning replications, this augmentation did not earn a larger study.
Because the interval spans both zero and the threshold, this is a statement about precision and budget,
not a demonstration that the effect is absent.

## 1. Why this report exists, and what kind of claim it can carry

Two findings are bundled here and must not be conflated.

1. A **technical audit** result: a numerical-contract defect in the training path, established by reading
   and executing the real code, plus the demonstration that repairing it restores learnability. This is
   an engineering result and stands regardless of the scientific outcome.
2. An **empirical pilot** result: a small, conditional, same-pool controlled comparison that missed a
   threshold fixed before the run.

The pilot is *not* an independently replicated study (there is one data pool and no untouched cohort),
*not* a method paper (no comparison against a nearest method or an alternative architecture), and *not*
an inferential negative (the interval does not exclude a useful effect). Reporting it as "augmentation
does not generalize" would misrepresent both the design and the numbers.

## 2. Background

The long-term question is whether a policy can be made robust to spatial shifts of the task layout
without collecting shifted demonstrations. The intervention tested is deliberately cheap: shift each
camera image by a few pixels during training only, and evaluate on layouts displaced in physical
workspace coordinates. It is only meaningful if the base learner actually solves the task, which the
audit showed it did not.

## 3. Data and lineage

All lineage rows are in `DATA_LINEAGE.csv`; the load-bearing facts:

* One historical demonstration pool collected by a `simulation_expert` source: 248 generation attempts,
  243 accepted episodes, 5 rejected, 0 deficient training cells.
* This study draws on a 29-episode catalog: **24 training IDs**, which are also exactly the IDs on which
  state and action statistics were fitted, and **5 validation IDs** held out of the fitting scope and
  never used for checkpoint selection. The wider pool's 40 candidate training IDs contributed 24; 16 were
  excluded from fitting.
* Image normalization constants are **declared, not fitted** (`bundle24.json → image_constants`).
* There are **zero independent data cohorts**. The 3 seed pairs (4407/4408/4409) are optimizer-seed
  replicates of one acquisition. 3,000 rollouts are therefore not 3,000 learning replications, and the
  unit of replication used in every statistic here is the seed pair.
* A reset window already observed by earlier runs (150000–150599) is refused by the v3 configuration, so
  the evaluation resets used (bases 150600/150700/150800) had not been consumed by prior campaigns. This
  is a reservation of reset seeds, **not** a new cohort of demonstrations.

## 4. Methods

### 4.1 The contract repair (audit-side)

`src/spatial/student_train.py::update()` accepts a pre-processor argument and never applies it, while
`validation_l1()` and deployment do. The repair is a training-side contract module,
`research/generalization/student_contract_v3.py`, which preprocesses exactly once per update after any
augmentation, refuses a pre-processor that drops required keys, requires the number of pre-processor
applications to equal the accumulation count, and binds its own SHA-256 into the run identity
(`student-contract-v3`, module `be0d5a0668f2cbe3…`). Deployment code was not modified; only the training
path was wrong. `src/` and `config/` were left untouched by the closure so that the frozen identity
remains byte-stable.

### 4.2 Treatment

Training-only image translation (`research/generalization/visual_shift.py::spec()`): one Bernoulli draw
per sampled example with probability 0.5; when enabled, each of the two cameras independently draws an
integer `(dy, dx)` uniformly from [−8, +8] inclusive (17 × 17 = 289 offsets per camera); 8-pixel replicate
padding, crop back to 224 × 224; no interpolation, resizing, reflection or rotation; action targets
unchanged; history frames of an example share one offset per camera. The transform is applied after the
deterministic 224 × 224 CHW conversion and before the single LeRobot pre-processor. It is
**always disabled at evaluation**. Offsets come from a private, checkpointable PCG64 generator, so no
global RNG stream is advanced and the control arm's sampling and initialization are untouched.

### 4.3 Training

ACT, 5,000 updates, microbatch 4 × accumulation 4, learning rate 1e-4, weight decay 1e-6, gradient clip
10, warmup 500, checkpoint every 1,000, float32, ImageNet-pretrained backbone with randomly initialised
policy, one job per arm per seed pair (6 jobs). The scientific checkpoint is `step_005000` for every
model; validation-best selection is forbidden, and the analysis binds the checkpoint from the manifest
rather than from the `terminal.json` `checkpoint` field, which points at the validation-best pointer.

### 4.4 Evaluation predicate and conditions (custom simulator, not a benchmark)

Success is this project's own MuJoCo PushT predicate: block-to-target planar distance ≤ **0.015 m** and
yaw error ≤ **5°**, with the environment's terminal flag cross-checked against the recomputed predicate
(`src/spatial/backend.py:81-94,131-142`); maximum 1,000 steps; 100 reset seeds per cell. A reset already
satisfying the predicate at placement is **excluded as ineligible** rather than counted as a success.

The four shifted conditions are of kind `joint` with |delta| = 0.020 m (`src/spatial/core.py:76-85`),
which displaces **both** the target sign and the block by the same vector. Consequently the
block-to-target *relation* that the predicate measures is preserved, while the *absolute* workspace
layout — and therefore the absolute action targets the policy must produce — changes. This is a property
of the harness, recorded here because it bounds interpretation (§6.2).

### 4.5 Pre-registered statistics

Endpoint: d_G, the success-rate difference (T − C) macro-averaged over the four shifted conditions within
a seed pair, then averaged over the three seed pairs. Secondary: d_H on the home condition. Frozen
screens (all in `research/generalization/visual_shift_analysis.py`, imported unchanged and never edited
after the run): mean d_G ≥ 0.05; at least 2 of 3 positive seed pairs; mean d_H ≥ 0; ≥ 80 eligible resets
per cell; the full 6 × 5 matrix complete; active time within a 24 h cap. Technical incompleteness takes
precedence over effect screens; the four verdicts are closed. Intervals are descriptive t intervals over
three paired effects (`df = 2`, t = 4.3027), labelled as such. Pooling over rollout rows is never a
decision quantity.

## 5. Results

### 5.1 Execution and integrity

6/6 models completed 5,000 updates with distinct weight fingerprints; 30/30 cells `PASS` and reconciled;
3,000 episode records re-verified by re-hashing 152.8 MiB of traces and recomputing distance and yaw from
the arrays, 0 rejected; 2,980 eligible resets, 20 initial-success exclusions, 0 technical ineligibility;
C and T reset sets identical in all 15 seed-condition combinations; zero integrity discrepancies; measured
active time 7.36382 h against the 24 h cap (2.636866 h training + 4.726953 h evaluation), with the timed
prefix counted inside its own job and no component unknown. The six `failure_*.json` records are
`PAUSED` prefix boundaries at update 101, not retries; the campaign recorded zero technical retries.

### 5.2 The registered endpoint

| Seed pair | d_G (pp) | d_H (pp) |
|---|---:|---:|
| 4407 | +4.2929 | +11.1111 |
| 4408 | +2.2727 | +8.0808 |
| 4409 | +0.5000 | +10.0000 |
| **Macro mean** | **+2.3552** | **+9.7306** |

Screens: matrix complete ✓; minimum eligible per cell 99 ✓; **mean d_G +2.3552 pp vs ≥ +5 pp ✗**;
positive pairs 3/3 ✓; mean d_H ≥ 0 ✓; cost within cap ✓. Verdict:
**`NOT_WORTH_REPLICATION_AT_THIS_BUDGET`**.

Descriptive intervals: d_G = +2.355 pp ± 4.714 → **[−2.36, +7.07] pp**, which contains both zero and the
+5 pp gate; d_H = +9.731 pp ± 3.808 → [+5.92, +13.54] pp.

### 5.3 Absolute rates, all cells, no averaging away

Percent of eligible resets (99 per cell for pairs 4407/4408, 100 for 4409):

| Seed | Arm | home | x − 20 | x + 20 | y − 20 | y + 20 |
|---|---|---:|---:|---:|---:|---:|
| 4407 | C | 28.28 | 30.30 | 17.17 | 13.13 | 21.21 |
| 4407 | T | 39.39 | 24.24 | 22.22 | 22.22 | 30.30 |
| 4408 | C | 35.35 | 25.25 | 12.12 | 18.18 | 23.23 |
| 4408 | T | 43.43 | 26.26 | 17.17 | 16.16 | 28.28 |
| 4409 | C | 32.00 | 33.00 | 24.00 | 15.00 | 29.00 |
| 4409 | T | 42.00 | 27.00 | 30.00 | 19.00 | 27.00 |

### 5.4 The shifted effect is not direction-uniform

Per-direction macro over seed pairs (descriptive; the registered endpoint is the mean over directions):

| Direction | d (pp) | Per-seed values (4407 / 4408 / 4409) |
|---|---:|---|
| x − 20 mm | **−3.684** | −6.1 / +1.0 / −6.0 |
| x + 20 mm | +5.367 | +5.1 / +5.1 / +6.0 |
| y − 20 mm | +3.690 | +9.1 / −2.0 / +4.0 |
| y + 20 mm | +4.047 | +9.1 / +5.1 / −2.0 |

One of the four registered directions is negative on average, and every direction has at least one seed
pair disagreeing in sign with its own macro mean. A uniform-robustness claim is therefore unsupported,
and no direction may be promoted to the endpoint after seeing which look favourable.

### 5.5 Aggregation sensitivity, with the comparison made against the same cells

A pooled rate is only a counterfactual for the macro endpoint if it covers the same conditions. The
first version of the analysis package pooled all five conditions — home included — and labelled the
result as the shifted contrast, which exaggerated how much the aggregation choice matters. Corrected,
and showing both quantities:

| Quantity | C | T | T − C |
|---|---:|---:|---:|
| **Macro over conditions then seed pairs** (frozen decision quantity) | 21.80 % | 24.16 % | **+2.3552 pp** |
| Pooled over the same four shifted cells | 21.81 % (260/1,192) | 24.16 % (288/1,192) | +2.3490 pp |
| Pooled over the whole matrix, home included | 23.83 % (355/1,490) | 27.65 % (412/1,490) | +3.8255 pp |

For this endpoint the aggregation choice is almost irrelevant: 2.3552 versus 2.3490 pp, because the
per-cell denominators are nearly equal (99 or 100). The larger +3.83 pp figure is a **different
estimand** that averages the strong home gain in, not a more favourable reading of the registered one.
All three remain below the +5 pp gate, and pooling is still not the decision quantity for the deeper
reason that 3,000 rollouts are not 3,000 learning replications. Both numbers are kept in
`POOLED_CONTRAST.json` under separate, self-describing keys.

### 5.6 The repair, measured against the defective baseline

| Campaign | Contract | Eligible resets | Successes | Rate |
|---|---|---:|---:|---:|
| Retired V1 `bba838ac665e` | defective | 2,980 | 12 (C 6 / T 6) | 0.40 % |
| Corrected V3 `80de56e3de9b` | `student-contract-v3` | 2,980 | 767 (C 355 / T 412) | 25.74 % |

Same task, same matrix size, same predicate. V1 ran under a different protocol and identity and is
excluded from every decision statistic in §5.2–5.5; the contrast is a before/after illustration of the
audit finding, not a treatment effect.

## 6. Discussion

### 6.1 What binds: precision, and the price of buying more

The decision quantity is limited by replication count, not by data volume. With three paired effects the
descriptive half-width is 4.714 pp, so the study cannot exclude a null shifted benefit *or* an
investment-sized one. Measured cost is 2.4546 h per seed pair; tripling replications would cost roughly
14.7 h to move the same estimate. Under the frozen rule that is the route the verdict closes, and the
closure is defensible precisely because it is a budget statement: the campaign declines to buy precision
about an effect whose *shape* already argues against the mechanism it was funded to test.

### 6.2 The shape of the result argues against its own mechanism story

Home gain exceeds shifted gain in all three pairs (≈ 4× on average). A treatment that produced
shift-invariant competence should not look primarily like a general performance lift. Two further
observations, stated with their limits:

* The augmentation is a **small image translation** (≤ 8 px, training-only), whereas the endpoint moves
  the whole layout by 20 mm in workspace coordinates and, because the shift is of kind `joint`, displaces
  target and block *together*. The predicate relation is thus preserved while absolute pixel positions
  **and** the absolute action targets the policy must emit both change. The endpoint therefore conflates
  a visual-shift demand with an absolute-action-distribution shift, and the treatment addresses only the
  first. This is a **design confound read off the harness code**, not a measured mediator; this study
  neither quantifies nor tests it.
* The direction-level negative (x − 20 mm) is inconsistent with a uniform robustness mechanism but is
  exploratory and unreplicated; three pairs cannot attribute it to anything.

The honest summary is that these data are at least as consistent with "the augmentation acted as generic
training-time regularization" as with "the policy became invariant to spatial shift". Distinguishing
those two is a different experiment from the one funded, and it can be attempted offline on the 3,000
trajectories already on disk rather than with new rollouts.

### 6.3 What the engineering half bought

The audit-and-repair cycle converted a degenerate learner (0.40 % success) into one that reaches 24–43 %
home rates on an eight-episode-scale budget, and did so while preserving the defective run as evidence
rather than deleting it. That is transferable to any later work in this harness: a training-path
normalization inconsistency can masquerade as a null scientific result, and the cheapest way to discover
it is to compare the executed training path against the deployed one, line by line.

## 7. Limitations

`LIMITATIONS_AND_NEGATIVE_RESULTS.md` is the authoritative list. In brief: one historical pool and zero
independent cohorts; three optimizer seed pairs as the entire replication budget; descriptive
approximate intervals at `df = 2`; a custom simulator predicate that forbids rate comparison against any
standard benchmark or against the CubePlace harness; a registered endpoint confounded as described in
§6.2; per-direction breakdowns exploratory; a non-blind development loop in which the planner's expected
values were known before this closure was written (the closure changed no threshold, and its adapter is
tested against synthetic fixtures with known below- and above-threshold answers); and an identity caveat —
`FREEZE.json` does not store the bound source list, so the digest is re-derivable only from the
repository as it stood at analysis time.

## 8. Permitted and prohibited wording

Permitted: "a pre-registered pilot found a +2.36 pp shifted-endpoint gain, below its +5 pp investment
threshold, in a corrected ACT training contract on a single historical PushT pool".

Prohibited: any claim that the augmentation "fails to generalize", "does not help", or "is inferior";
that spatial generalization is solved or impossible; any independent-cohort, cross-task, cross-architecture
or method-novelty claim; any presentation of the home gain as the endpoint; any use of the retired V1 or
the failed first V3 identity as a replicate; any implication of journal acceptance or of publication of
data.

## 9. Data and code availability

Everything cited is on disk in this repository and hashed in `SOURCE_HASHES.json`: the frozen run
(`runs/l1_visual_shift_80de56e3de9b`, including `FREEZE.json` and all 3,000 episode records), the analysis
package (`reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r2/`), the audit that motivated the
repair (`reports/l1_contract_audit_20260928T1947Z/`), the repair contract module and the offline adapter
(`scripts/l1_visual_shift_v3_analysis.py`) with its 19 synthetic-fixture tests. The first delivery of the
analysis package (`.../final_analysis/`) is preserved byte-for-byte together with `ERRATA_R1.md`, which
records the two reporting defects found while assembling this paper and the fact that no decision number
changed; this manuscript supersedes it, and §5.5 is the corrected text. No dataset or model is
publicly released by this document, and no release is implied. Figures derive deterministically from
`figure_data/` through `build_figures.py`; none was generated by an image model, and the paper's rebuild
reproduces the analysis package's PNGs byte for byte (see `FIGURE_BUILD.json`).

## 10. Figure captions

**Figure 1 — Absolute success rates by seed pair and endpoint.** Grouped bars for the control (C) and
augmented (T) arms on the home condition and on the mean of the four shifted conditions, for each of the
three seed pairs. Y-axis is percent of *eligible* resets (denominators 99 or 100 per cell), annotated on
each bar. Home and shifted series use four visually distinct colours so that colour encodes exactly what
the legend claims. The point of showing per-pair bars rather than a single mean is that the shifted gain
collapses to +0.5 pp in pair 4409.

**Figure 2 — Shifted-endpoint effect per direction and seed pair.** T − C success-rate difference in
**percentage points** (not percent) for each of the four registered shift directions, one bar per seed
pair, with the frozen +5 pp investment gate drawn as a dashed reference line and a zero line. Per-seed
values are annotated. The registered endpoint is the mean over directions; the per-direction bars are
labelled descriptive in the title because they were not part of the frozen decision. One direction
(x − 20 mm) is negative on average.

**Figure 3 — Measured cost against the frozen cap.** Stacked horizontal bars for training (2.636866 h,
6 jobs) and evaluation (4.726953 h, 30 cells) with the 24 h cap as a dashed line; total 7.36382 h. The
axis is labelled as active GPU hours from receipts — a subtotal for this identity, not wall-clock time —
and the manifest records that the timed prefix is counted inside its own job and that six pause records
are not retries.

## 11. Table of source artifacts

| Artifact | Role |
|---|---|
| `reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r2/DECISION.json` | screens, verdict, intervals, rates, counts, cost |
| `.../CELL_COUNTS.csv` | 30 cells with recomputed and gate-reported counts |
| `.../FULL_CONDITION_TABLE.csv` | 30 seed × condition × arm rates and denominators |
| `.../POLICY_RECEIPTS.csv` | six checkpoints, weight and processor fingerprints |
| `.../PAIRING_ELIGIBILITY.csv` | C/T reset-set equality per seed × condition |
| `.../POOLED_CONTRAST.json` | pooled aggregation, labelled non-decision |
| `.../INTEGRITY_AND_COST.md` | verification method, exclusions, retry accounting, identity caveat |
| `.../CLAIM_LEDGER.md`, `.../HANDOFF.md` | claim statuses; reproducible command and blockers |
| `reports/l1_contract_audit_20260928T1947Z/` | the contract defect that motivated the repair |
