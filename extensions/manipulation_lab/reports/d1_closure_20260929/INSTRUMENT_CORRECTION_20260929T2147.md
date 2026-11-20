# Instrument correction — the D1 bottleneck reading is reversed

Recorded: 2026-09-29T21:47+08:00, while building the Stage06 discriminator.
Affected files: `FAILURE_ANALYSIS.md` §4 and §"Two competing explanations", `DECISION.md` §4.
Those documents are left byte-for-byte intact below this note; this file is the correction, not a rewrite.
Evidence directory: `extensions/manipulation_lab/reports/d1_stage06_release_retreat_20260929/`.

## What was claimed

> The traces support E1 for 4 of the 5 near-misses (recontact plus sub-3-step persistence) and leave
> exactly 1 episode compatible with E2. — `FAILURE_ANALYSIS.md`

That is, "the policy comes back and knocks the cube" was reported as four times more likely than
"the endpoint refuses a placement that actually held".

## What the corrected instrument says

Coding the same 20 episodes under the endpoint's own arithmetic over the **whole** trajectory gives the
opposite split of the same 5 near-miss episodes:

| | as closed (`v1`, first opportunity only) | corrected (`v2`, best stretch anywhere) |
|---|---|---|
| BEHAVIOURAL_RECONTACT | 4 | **1** |
| METRIC_SENSITIVE_CANDIDATE | 1 | **4** |
| PLACEMENT_NOT_SUSTAINED / DISTURBED / UNDETERMINED | 0 | 0 |
| SUCCESS (`settled_registered`) | 1 | 1 (unchanged) |

Pool 1 `881011` is the whole difference: its first release is knocked away after 1–2 rows, but each of
episodes 001/002/003 then produces a **later** stretch in which the cube is released, table-supported,
inside the 18 mm goal tolerance and quiet for 6, 10 and 5 consecutive rows — the registered endpoint's
own requirement is met by every one of them, with only the 45 mm withdrawal term unsatisfied. The old
instrument never looked past the first attempt, so it credited those to behaviour.

`held_without_withdrawal` per policy is 3/4 (`881011`), 0/4 (`881021`), 1/4 (`882011`, the success),
0/4 (`882031`), 1/4 (`882051`).

## Why the corrected rule is the registered one

The old classifier used a hand-picked `RECONTACT_WINDOW_STEPS = 5` beside the endpoint's own
`stable_seconds × control_hz = 5`, and the two could disagree by one row at the boundary. The v2
instrument deletes that private constant: blame is assigned by whether the placement-minus-withdrawal
conjunction reached **the endpoint's own** stability requirement somewhere in the episode. There is no
tunable left to disagree with the metric under audit.

Reproduce:

```
cd extensions/manipulation_lab
PYTHONPATH=src ./.venv-train/Scripts/python.exe scripts/d1_release_retreat_scorer_20260929.py \
  $(ls -d runs/evaluation/*d1_pool*_home_20260928_001)
PYTHONPATH=src ./.venv-train/Scripts/python.exe -m pytest tests/test_d1_release_retreat_scorer.py -q
```

`tests/test_d1_release_retreat_scorer.py::test_a_later_stretch_held_decides_the_blame_not_the_first_attempt`
is the fixture that pins this, and the mutation harness in
`reports/d1_stage06_release_retreat_20260929/MEASUREMENTS.md` §6 shows that "blame the FIRST attempt"
now fails the suite instead of passing it.

## What this does NOT change

- Pool verdicts and gate arithmetic: pool 2 stays a valid **FAIL** at 1/3 home-positive delivered
  policies and 1/12 episode successes; pool 1 stays technically incomplete (2 delivered, 1 screened
  out, 3 interrupted); the two-pool confirmation stays **NOT_ESTABLISHED**.
- No statement of reliable nominal competence, and no independent-data confirmation. The corrected
  reading does not make the candidate pass anything.
- The candidate ledger, discrepancy log and technical/scientific dispositions are unaffected.
- The reused demonstration dataset and reused 880300–880303 development resets stay disclosed.

## What this does change for Stage06

"Endpoint too strict" is no longer a minority reading of the existing traces — but it is also not
established, because two further measurements (same directory) show the endpoint is comfortably
attainable and that the student episodes are being ended by an unrelated rule:

1. `EXPERT_COHORT_SCORING.json` — 83 of 84 demonstration episodes satisfy the **registered** endpoint
   (release, hold, then withdraw to ≈69–70 mm, far beyond the 45 mm term). The withdrawal is not a
   behaviour the endpoint demands of students that the data never showed.
2. `ACTION_ENVELOPE.json` — 4 of the 5 near-misses end with a commanded target below the table plane
   (`z-low`, exceeded by 0.40–1.88 mm), which `env.py` raises on and the runner turns into
   `policy_failure`. Those episodes held the cube at 8.4–10.1 mm and still had 23–86 rows of budget
   left. So "hovering, never withdrawing" and "episode killed while pressing into the table" are
   entangled inside the same episodes, and the traces alone cannot separate them.

The Stage06 question is therefore narrower than the original E1-vs-E2 pair, and it is stated in
`plans/20260929_d1_stage06/NEXT_STUDY_CHARTER.md`.
