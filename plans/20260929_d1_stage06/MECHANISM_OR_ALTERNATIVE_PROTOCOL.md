# Stage06 mechanism finding, and what protocol consequence follows

CubePlace branch · 2026-09-29T22:20+08:00 · route B of `plans/20260928_v02_staged/06_NEXT_HYPOTHESIS_AND_CONFIRMATION.md`.
Evidence: `extensions/manipulation_lab/reports/d1_stage06_release_retreat_20260929/MEASUREMENTS.md`.
Design charter: [NEXT_STUDY_CHARTER.md](NEXT_STUDY_CHARTER.md). This document authorises nothing.

## 1. The question that survived the closure analysis

D1 asked whether the five delivered policies can place a cube on the goal at home. Pool 2 answered
**no** (1 of 3 delivered policies home-positive, 1 of 12 episodes), pool 1 is technically incomplete,
and the conjunction across the two pools is **NOT_ESTABLISHED**. That verdict is untouched.

The closure pass then narrowed the *scientific* question to a single segment: what happens **after the
jaw opens over the goal**. The original framing was a two-way split — either the behaviour destroys the
placement (E1) or the endpoint refuses a placement that physically succeeded (E2). Both halves of that
pair are now measured, and both turn out to be wrong as stated.

## 2. What the existing artifacts establish

Established, reproducible, and each tied to a file in the evidence directory:

1. **The endpoint is attainable and the withdrawal is demonstrated.** 83 of 84 demonstration episodes
   satisfy the *registered* conjunction, reaching ≈69–70 mm of separation against a 45 mm term.
   `EXPERT_COHORT_SCORING.json`.
2. **Students stop issuing the retreat at exactly one moment.** Across the whole episode the failing
   policies do command upward motion (median upward-row share 0.104 / 0.362 / 0.338 for 881011 / 881021 /
   882031 — they lift the cube, so the primitive is present). In the 5 of 6 released episodes that fail,
   the upward-command share **after the release is 0.000**, and they instead press downward, ending with
   a commanded target 0.40–1.88 mm *below the table plane*. `UPWARD_COMMAND_MAP.json`,
   `POST_RELEASE_COMMANDS.json`, `ACTION_ENVELOPE.json`.
3. **The student's release state is not exotic on the separation axis.** Where the expert was when it
   began retreating, gripper-to-cube distance was 4.77–6.49 mm (median 5.39). The failing students were
   at 8.45–10.12 mm at their own placement row. `MEASUREMENTS.md` §4.
4. **Censoring is real but it is downstream.** Episode deaths are `z-low` rejections — descending into
   the table — never `z-high` rejections while ascending. So the policy was not cut off mid-retreat;
   it was never retreating. 0 of 84 expert episodes ever leave the box; 10 of 20 student episodes end on
   `Action leaves the development workspace` and 3 on `Unreachable action target`.
5. **The duration term is demonstrated at zero margin.** In all 83 successful demonstrations the
   credited stretch is exactly 5 rows — the requirement itself — occupying a median 5.6% of the episode
   frames, and it sits at the very end of the recording. The single closest student case,
   `pool2_seed882051` episode 003, crossed 45 mm at its release row, came back down over 159 rows, and
   reached 4 of 5 withdrawal-satisfied rows.

## 3. What this kills, and what it does not

**Refuted as stated:** "E2 — the endpoint rejects physically correct placements." The endpoint's
distance term is met with ~50% margin by every demonstration, and no student episode ever held a
placement *and* withdrawn.

**Refuted as stated:** "E1 — the policy re-contacts and knocks the cube away" as the dominant story.
That reading depended on coding only the first placement attempt; coding the endpoint's own arithmetic
across the trajectory reverses the split to 4 metric-sensitive : 1 behavioural
(`reports/d1_closure_20260929/INSTRUMENT_CORRECTION_20260929T2147.md`).

**Not settled, and this is the residue worth one measurement:** *why* the retreat conditional never
fires. The traces cannot answer it, because they only show what the policy did inside its own closed
loop. Two explanations remain, both consistent with everything above:

- **H1 — the mapping exists but does not fire on the policy's own state.** Given a demonstrated
  post-release frame the network would predict ascent, but its closed-loop state at release differs
  from the demonstrated one in the visual/proprioceptive features it conditions on, so the retreat never
  triggers. Prediction: teacher-forced predictions on **unseen** demonstrated post-release frames show
  retreat-direction agreement comparable to elsewhere in the episode.
- **H2 — the conditional was never learned.** The retreat is ~5.6% of demonstration frames and its
  credited part is 5 of 5 rows at the trajectory tail, so a per-step L1 objective has almost nothing to
  fit there. Prediction: teacher-forced predictions on the same unseen frames show **no** retreat
  direction, while the same model still tracks demonstrated direction in the dense phases.

Existing data cannot separate these; both predict exactly the observed closed-loop behaviour. The
separating measurement is inference-only, uses artifacts already on disk, and needs no env step, no
training and no collection. It is chartered in [NEXT_STUDY_CHARTER.md](NEXT_STUDY_CHARTER.md).

## 4. Protocol consequences that follow whether or not the probe runs

1. **Do not touch D1's endpoint or its verdict.** No retroactive threshold edit, no redefinition of
   `retreat`, no re-coding of pool results. `relaxed-coding` versions of a gate are how a negative
   becomes invisible; the registered arithmetic stands.
2. **Report the envelope rule as a named confound of the home gate.** The runner converts a single
   out-of-envelope command into `policy_failure`, so 13 of 20 student home episodes are terminated by a
   validity rule rather than by task time or task outcome. Any future gate that claims to measure
   *competence* must report envelope deaths beside its success rate, as a separate field, not merged
   into either the numerator or the denominator. This is a reporting change, not a threshold change.
3. **If a D1 successor is ever designed, the demonstration protocol needs a stated retreat segment with
   margin** — currently the expert satisfies 5-of-5 rows with zero slack, which is a data artifact that
   makes the duration term unforgiving. That is a design requirement for a *new* preregistration, not a
   fix to the frozen one.
4. **Spatial generalisation is off the table for this candidate.** Running a spatial scan on policies
   that do not produce a credited home placement in 19 of 20 episodes would measure nothing about
   generalisation. The original Stage06 instruction stands: no spatial-generalisation experiment on the
   assumption that nominal competence exists.

## 5. Alternatives considered and rejected now

| Alternative | Why not now |
|---|---|
| Re-run the 5 checkpoints on a fresh sealed reset block (886001–886016 verified unused) | Measures the same closed-loop failure again. It cannot distinguish H1 from H2, because the distinguishing variable is the *input state distribution*, not the reset distribution. Costs GPU exclusivity for a read we already have twice. Held in reserve only for a branch that the probe declares. |
| Collect new demonstrations emphasising retreat, then retrain | This is the H2 remedy, and spending it before knowing whether the mapping exists is exactly the "another batch of six seeds" failure the Stage06 task forbids. |
| Change the runner to clamp out-of-envelope actions instead of raising | Alters the environment contract bound into every frozen identity (`env.py` sha256 `7d473590…`, bound into the dataset task contract and every run identity). It would invalidate the comparison to D1 and is a new experiment, not a repair. |
| Loosen `retreat_distance` or `stable_seconds` | Would rescue the candidate by editing the metric after seeing its verdict. Refused. |
| Close CubePlace outright today | Premature: one inference-only measurement is pending whose two outcomes route to different objects (execution design vs data protocol). If that measurement is ambiguous, closing becomes the right call — see the charter's stop rule. |
