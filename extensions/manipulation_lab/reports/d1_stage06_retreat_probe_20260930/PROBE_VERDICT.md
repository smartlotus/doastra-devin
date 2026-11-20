# Stage06 retreat-conditional probe — registered read and what it says

Run 2026-09-29T23:15+08:00. Charter: `plans/20260929_d1_stage06/NEXT_STUDY_CHARTER.md` (design constants
unchanged before, during or after this read). Instruments:
`scripts/d1_retreat_conditional_probe_20260930.py`, cells in `PROBE_CELLS.csv` / `PROBE_REPORT.json`.

## 1. Registered outcome

**Branch D — the read sits in the undecided band; the question closes as an information gap.**

The frozen table (charter §7) requires ≥ 4 of 5 policies at held-out retreat agreement ≥ 0.70 for A, and
≥ 3 of 5 at ≤ 0.30 for B. Neither fired:

| Policy | held-out retreat agreement | trained-frame | delta | control (descending anchors) |
|---|---:|---:|---:|---:|
| pool1 881011 | 0.400 | 0.923 | +0.523 | 1.000 |
| pool1 881021 | 0.979 | 1.000 | +0.021 | 0.974 |
| pool2 882011 | 1.000 | 1.000 | 0.000 | 1.000 |
| pool2 882031 | 1.000 | 1.000 | 0.000 | 1.000 |
| pool2 882051 | 0.325 | 1.000 | +0.675 | 0.947 |

3 high (≥ 0.70), 0 low (≤ 0.30), 2 memorisation deltas ≥ 0.30 — so A, B and C all miss and the
registered read is D. **No threshold was adjusted after seeing these numbers.**

Technical status: complete. 1 850 of 1 850 planned cells, no budget stop, `technical_stop: null`, 0
episodes without a retreat anchor. Builder equivalence verified against `ChunkDataset.batch` with
`max_abs_difference = 0.0` on all three input keys. Preflight recorded an idle GPU
(`gpu_utilization_percent: 0`, `other_gpu_compute_processes: []`).

## 2. What the cells actually show, beyond the label

D is the registered answer, but the read is far from uninformative. Three findings, in decreasing order
of confidence.

**(a) The deficit is a timing problem in one policy, not an absent action.** Bucketing 881011's held-out
agreement by how many rows after the *demonstrated* release its anchor sits:

| rows after demonstrated release | 1–4 | 5–8 | 9–12 | 13–18 |
|---|---:|---:|---:|---:|
| 881011 | 0.00 (4) | 0.04 (75) | 0.18 (77) | **0.77 (124)** |
| 882051 | 0.50 (4) | 0.57 (75) | 0.44 (77) | **0.10 (124)** |
| 882011 / 882031 / 881021 | 1.00 | ~0.97–1.00 | ~0.96–1.00 | 0.99–1.00 |

The demonstrations begin ascending 13–18 rows after release. 881011 gets the direction right in exactly
that late band and wrong in the early band — a ~13-step lag at the release transition, which is precisely
what its closed-loop traces showed (hover at 8–10 mm, then press into the table). 882051 runs the opposite
way: it is least willing to ascend late, and its recorded rollout matched (crossed 45 mm, then returned).

**(b) Sign agreement overstates competence, because the amplitude is far short.** At the same anchors the
demonstrated command saturates near `dz = +0.81` while the agreed predictions are much weaker:

| Policy | median predicted dz (held-out) | median `dz_l1` |
|---|---:|---:|
| 881011 | −0.0103 | 0.616 |
| 881021 | +0.8025 | 0.272 |
| 882011 | **+0.1734** | 0.244 |
| 882031 | **+0.3817** | 0.447 |
| 882051 | −0.0219 | 1.007 |

`max_delta` is 8 mm per control step, so a median `dz ≈ 0.17` is ≈ 1.4 mm/step: clearing the 45 mm term
would take ~32 steps where the demonstration takes 13–18. Two of the three "agreeing" policies therefore
agree in direction while being several times too slow — and the endpoint's 0.5 s stability window is
never part of this metric. Any successor design must treat amplitude, not direction, as the quantity of
interest.

**(c) The control rules out "it just says up", but not "it keeps moving".** On anchors where the
demonstrated action descends, all five policies predict descent (0.947–1.000). So the readout does track
the demonstrated direction locally. However, both a release-conditional and a plain velocity-continuation
readout would pass that control. The cells that could separate them — anchors right at the
descent→ascent reversal — are only 4 per policy in this pass, because anchors were spread over the
eligible window and most eligible rows are late. This probe therefore **cannot** establish that any
policy conditions on "I just released at the goal"; it can only exclude an indiscriminate upward bias.

## 3. Consequences, staying inside what was authorized

1. **Charter §7 branch D authorises:** closing CubePlace's current candidate with an explicit information
   gap and returning it to the planner. It authorises nothing else — no re-run, no new seeds, no new
   demonstration collection, no retraining, and no further diagnostic of the same shape.
2. **The registered D1 verdicts are untouched by this result.** Pool 2 stays a valid FAIL (1/3 delivered
   policies home-positive, 1/12 episodes), pool 1 stays technically incomplete, and the two-pool
   confirmation stays NOT_ESTABLISHED. Nothing here makes any policy competent: in closed loop these
   same five checkpoints produced a credited placement in 1 of 20 episodes.
3. **Finding (a) contradicts my own §4 of the closure report in a useful direction.** The earlier
   "hover at 5–8 mm and never retreat" and the new "~13-step lag, correct late" are different claims about
   the same policy; the probe is the better-instrumented of the two, and it says the behaviour is present
   with the wrong timing and the wrong gain rather than missing.
4. **The three limitations are binding, not cosmetic:** 5 policies is a routing sample, not an estimate;
   every frame comes from the same simulator, task contract and expert pipeline (this is not independent
   data, and it cannot show generalisation); and the measured quantity is a single-frame
   `predict_action_chunk`, not `select_action` under temporal ensembling, so it does not reproduce the
   deployed inference path.

## 4. Cost, measured rather than borrowed

- Rehearsal: 4 cells, 0.938 s set → 0.2345 s/cell, which projected to 433.8 s and was used for the go /
  no-go decision before any batch ran.
- Actual pass: 1 850 cells in 21.56 s of an 1 800 s cap; median 0.00375 s/cell, p90 0.00400, first-call
  max 0.17975.
- The rehearsal figure over-stated per-cell cost by ~60× because it folded CUDA context and
  first-call initialisation into a four-cell average. Reporting both numbers is the point: the
  conservative bound still cleared the cap, and the projection error is now on the record instead of
  hidden by only quoting the favourable figure.

## 5. Verification actually performed

- `pytest tests/test_d1_retreat_conditional_probe.py tests/test_d1_release_retreat_scorer.py -q` →
  **79 passed**.
- Mutation harness on this final file: 19 applied defects, **19/19 CAUGHT, surviving mutants none**
  (`PROBE_MUTATION_LOG.txt`). The harness re-imports the suite fresh per mutant, so a mutant cannot be
  masked by module state. Two of the patterns are worth naming because they are the failures most likely
  to happen for real here: serving state without the goal reference channel, and loosening the
  builder-equivalence tolerance.
- Nothing was launched besides inference on the five frozen checkpoints. No environment step, no
  training, no collection, no lock cleared, no artifact overwritten — the output directory did not exist
  before this run and the probe refuses to overwrite one that does.

## 6. Handoff

The chartered question is answered as far as this design allows, and its registered answer is **D**.
The productive residue is not a new experiment of the same shape; it is a design fact for whatever comes
next: **the retreat exists in these policies with the wrong timing and roughly one fifth of the
demonstrated gain, and the registered endpoint never measures gain at all.** Choosing what to do about
that — a protocol whose endpoint scores amplitude and lag, an inference-side change, a demonstration
protocol with margin, or stopping CubePlace — is the planner's and owner's call, not mine to make from
here.
