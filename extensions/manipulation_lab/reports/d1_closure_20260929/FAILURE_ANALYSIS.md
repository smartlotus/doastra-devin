# D1 nominal-failure diagnosis — the 20 home episodes of the five delivered policies

> **CORRECTED 2026-09-29T21:47 — read `INSTRUMENT_CORRECTION_20260929T2147.md` before using §4.**
> The E1:E2 split reported below (4 behavioural : 1 metric-sensitive) is an artifact of coding only the
> *first* placement opportunity. Coding the endpoint's own stability requirement over the whole
> trajectory reverses it to 1 : 4. Everything else in this file still stands.

Task L1-CUBEPLACE-D1-CLOSE steps 5-7 · Coded 2026-09-29 by
`_code_episodes.py` under `FAILURE_CODING_SPEC.md` version 1 (written before outcome inspection) ·
Follow-up measurements in `_analyse_offline_followups.py` → `OFFLINE_FOLLOWUP_ANALYSIS.json`.
Row-level data: `EPISODE_FAILURES.csv` (20 rows, byte-identical across two runs).

Coverage: 5 delivered policies × 4 home resets = **20 episodes, all coded, none missing, none
`UNKNOWN`**. Every trace checksum matched its receipt and the registered predicate recomputed from raw
truth arrays reproduced the receipt's `success` and `lifted` in 20/20 cases.

## Stage distribution (first unachieved stage in the frozen prerequisite order)

| Stage | Episodes | Meaning of the row set |
|---|---:|---|
| `APPROACH_CONTACT` | 9 | no finger-object contact ever recorded |
| `GRASP` | 1 | contact recorded, never simultaneously fixed and moving |
| `LIFT` | 0 | — |
| `TRANSPORT` | 3 | lifted, but the cube never entered the 18 mm goal tolerance |
| `PLACEMENT_ATTEMPT` | 1 | lifted and transported, never release-with-support |
| `PLACEMENT_SETTLED` | 5 | release, support and proximity achieved, the 5-step settle never held |
| `NONE` (success) | 1 | the registered endpoint |

Termination records, kept separate from the ladder: `policy_failure` 13, `timeout` 6, `success` 1.
Recorded error strings: "Action leaves the development workspace" 10, "Unreachable action target: IK
residual …" 3, none 7. These say how a rollout ended, not which manipulation stage failed; no causality
is inferred from them.

Two families, cleanly separated: **10 of 20 episodes never acquire a grasp at all** (9 contact-free plus
1 contact-without-grasp), and **6 of 20 get as far as the settle test**, of which one passes.

## Per-policy cross-tabulation against the screen and the dx proxy

| Policy | w1 | rule v3 at w1 | registered 2nd window | dx amplitude | dx mae | dx gate | lifted | home successes | first-failure stages |
|---|---|---|---|---|---|---|---|---|---|
| pool1 881011 | 0.286320 | accept | not applicable | 0.70918 | 0.04601 | pass | 4/4 | **0/4** | PLACEMENT_SETTLED ×4 |
| pool1 881021 | 0.267058 | accept | not applicable | 0.58943 | 0.05309 | pass | 2/4 | 0/4 | APPROACH ×2, TRANSPORT, PLACEMENT_ATTEMPT |
| pool2 882011 | 0.270829 | accept | not applicable | 0.54957 | 0.05598 | pass | 1/4 | **1/4** | APPROACH ×3, NONE |
| pool2 882031 | 0.333413 | pending | 0.268162 accept | 0.32717 | 0.07154 | pass | 2/4 | 0/4 | APPROACH ×2, TRANSPORT ×2 |
| pool2 882051 | 0.325659 | pending | 0.231191 accept | 0.56823 | 0.05161 | pass | 1/4 | 0/4 | APPROACH ×2, GRASP, PLACEMENT_SETTLED |

Descriptive statements this supports:
- **Proxy passage is insufficient.** 5/5 delivered policies pass the validation dx gate, and every
  logged window is deep-band or band-cleared, yet the home endpoint is met by 1 of 20 episodes
  (5 %) and 1 of 5 policies. This is the observation the preregistration's companion metrics could not
  make, because pool 1's log recorded `pending_analysis` for two diagnostics that in fact exist and pass
  (see `DISCREPANCIES.md` D-1).
- **No ordering in these values predicts the outcome.** Highest dx amplitude (0.70918) belongs to the
  policy with 4/4 lifts and 0/4 successes; the lowest (0.32717) to a policy with 2/4 lifts and 0/4;
  the only success sits mid-range (0.54957). Lowest w1 (0.267058) delivered 0/4.
- **Not claimed:** that any dx or window value is or is not a predictor, and no threshold is refit here.
  Five policies, twenty correlated episodes, one dataset, reused resets — the sample cannot carry
  either statement, and refitting on the same endpoints that produced the failure pattern would be
  circular by construction.

## Where the non-grasp family breaks

Nine contact-free episodes record `min_object_ee_distance` between 0.0141 m and 0.0718 m, so the arm
passes within tens of millimetres without establishing the recorded contact booleans; four of the nine
end within 15-34 steps with an out-of-workspace or IK-residual message. Three of them belong to pool 2
882011, the policy that also produced the only success (episode 001, 157 steps): within one policy,
three resets die immediately and one completes the task. That is reset-to-reset variance inside a single
network, not a between-policy effect, and with n=4 per policy nothing stronger can be said.

## The single decision-relevant bottleneck: the post-release conjunction

Chosen because it is the only place where the traces contain a repeated, quantified near-miss rather
than an early termination. Six episodes reached "everything except gripper retreat"; the follow-up
instrument reports:

| Measurement | Count |
|---|---|
| Episodes ever achieving planar ∧ supported ∧ released after lift | 6 / 20 |
| Episodes whose **sole** failing conjunct, at those steps, is `retreat` (≥ 45 mm separation) | 5 |
| Registered endpoint recomputed from raw traces | 1 / 20 |
| Same endpoint with only the `retreat` conjunct removed, stability unchanged | 5 / 20 |
| Persistence after the first such step: `PLACED_AND_HELD` (≥ 5 steps, no contact) | 2 |
| Persistence: `HELD_BRIEF` (1-3 steps) / `LOST_IMMEDIATELY` | 3 / 1 |

Read the last two rows together, because they cut against each other and that is the informative part.
The one policy that got closest — pool 1 881011, four of four lifts, four of four at the settle test —
held its placement for **1, 1, 3 and 0 steps** after the release-with-support step, with
`recontact_after = true` in all four and a minimum end-effector-to-object distance of 0.0049-0.0077 m.
Its cube did not stay put after release. The two `PLACED_AND_HELD` cases are the registered success
(68 steps of contact-free placement) and pool 2 882051 episode 003, which held 8 steps contact-free
yet still failed the registered conjunction.

So the retreat conjunct is *not* being shown to reject correct placements in four of the five cases:
the placement itself did not persist. Only one episode is consistent with a metric-sensitivity reading.

### Two competing explanations, and what would separate them

- **E1 — behavioural: the policy does not complete release-and-withdraw.** ACT under this recipe
  (chunk 16, 4 action steps, 10 000 updates, uniform sampling) learns to close, lift and set down, but
  keeps the end-effector within about 5-8 mm of the cube and re-contacts it, or nudges the cube out of
  tolerance immediately after opening the jaw. Under this explanation the endpoint is reporting a real
  capability gap and no metric change would fix it.
- **E2 — endpoint sensitivity: the conjunction is stricter than "placed".** `retreat ≥ 45 mm` must hold
  together with proximity, table support, release and low speed for 5 consecutive 10 Hz steps. A policy
  that sets the cube down accurately and hovers, or that leaves it resting near the goal while the
  closed gripper passes over it, is scored as failure even though a human would call it placed. Under
  this explanation the 0/2 and 1/3 numbers understate nominal capability.

The traces support E1 for 4 of the 5 near-misses (recontact plus sub-3-step persistence) and leave
exactly 1 episode compatible with E2. They cannot settle it, for two recorded reasons: nothing in the
trace distinguishes *why* contact re-established (policy intent versus the cube being pushed by the
fingers), and the persistence test depends on a derived threshold choice (`≥ 5` steps) inside a
measurement that was never designed to be adjudicated — my own instrument's constant, not a registered
one.

**Minimum new measurement that would separate them** (a proposal, and explicitly not an authorization to
run anything): re-evaluate the **same five frozen checkpoints** on the same four home resets with the
per-step tracker conjunction recorded in each episode receipt — `planar`, `supported`, `released`,
`retreat`, `stable`, `lifted`, plus object velocity since first release — without changing training,
thresholds or the acceptance rule. Under E1, the recontact and lost-placement pattern persists
(≈4-5 of 5). Under E2, placements that survive contact-free for ≥ 5 steps while only `retreat` fails
become the majority. Cost is evaluation-only: these five home evaluations recorded 8.3-14.8 s each, 60.3 s
in total, so this is minutes rather than an arm.

## Disclosures carried forward

- Rule v3's thresholds were calibrated on 11 previously observed endpoints from this project's own
  development history (learn group ≤ 0.3007, failure group ≥ 0.3327) — recorded in
  `plans/20260928_d1_deepline/D1_PREREGISTRATION.md` §1 as a required disclosure. D1 was its
  out-of-sample test; nothing here re-derives those numbers.
- Both pools share `datasets/m1_research_20260925_001` (bundle `563afa5719db42bf…`) and the home resets
  880300-880303, a reused development evaluation profile. These are optimizer-seed groups, not
  independent acquisition cohorts, and the home episodes are not untouched confirmation data.
- The 5 non-delivered candidates produced no home episodes at all; their absence is recorded in
  `CANDIDATE_LEDGER.csv`, and no partial checkpoint is scored as a policy outcome.
- `lifted` is a recorded receipt field; every stage label in this document is **derived** from recorded
  geometry and contact booleans by the frozen specification, and the trace `phase` field carries only
  `student_act`, so no task phase was read from it.
