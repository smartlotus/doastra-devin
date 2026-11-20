# Stage06 measurement pass — release-and-withdraw on existing artifacts

Reviewed 2026-09-29T21:47+08:00. CPU only. No rollout, no training, no process control, nothing launched.
Every number below is recomputed by `_measure_release_retreat.py` in this directory from the artifacts
named in `SOURCE_LIST`; nothing is transcribed from a report.

## 1. Objects bound

| Object | Identity |
|---|---|
| instrument | `scripts/d1_release_retreat_scorer_20260929.py` sha256 `211725fa028671cc5d554f1540c1084464fa6a85f0b2437e35aa83dc88355414`, schema `d1-release-retreat-score-v2` |
| tests | `tests/test_d1_release_retreat_scorer.py` sha256 `41f8210c995e5d570e363287cfd67301d675dfb18432e28b12cdb658302f5863` |
| measurement pass | `_measure_release_retreat.py` sha256 `d8f411d8d2e2e9067e21b9da46e948760ad7b6ba2fdf40b9a2d230172f4b4c58` |
| environment contract | `src/manipulation_lab/env.py` sha256 `7d473590fa0706496b1a5e23b49a00f18f4f2497d603ce0c3e9fc26b65b4f737` |
| student cohort | 5 delivered D1 home runs, all checkpoints at step 10 000, `FROZEN_OBJECTS.json` holds each `state.pt` hash and training identity |
| demonstration cohorts | `runs/expert/m1_transport_research_20260925_001` (20) and `runs/expert/cube_place_cohort_a` (64) |
| task contract | `TaskSpec` so100-v1-dev: tolerance 18 mm, lift 30 mm, retreat 45 mm, stable 0.5 s at 10 Hz ⇒ 5 rows |

## 2. The two predicates on the same 20 student episodes

| Policy | eps | `settled_registered` | `settled_retreat_free` | near-miss classes |
|---|---:|---:|---:|---|
| pool1 881011 | 4 | 0 | 3 | 3 METRIC_SENSITIVE_CANDIDATE, 1 BEHAVIOURAL_RECONTACT |
| pool1 881021 | 4 | 0 | 0 | none reached a placement row |
| pool2 882011 | 4 | 1 | 1 | 1 SUCCESS, 3 NO_OPPORTUNITY |
| pool2 882031 | 4 | 0 | 0 | none reached a placement row |
| pool2 882051 | 4 | 0 | 1 | 1 METRIC_SENSITIVE_CANDIDATE, 3 NO_OPPORTUNITY |
| pooled | 20 | **1** | **5** | 4 metric-sensitive : 1 behavioural |

Best-stretch lengths without withdrawal: 6, 10, 5 rows (881011), 69 rows (882011, credited), 9 rows
(882051). 14/20 episodes never produced one placement row after a lift; 10/20 never lifted.

## 3. Is the endpoint attainable? The demonstrations answer

| Cohort | episodes | reached a release | ever withdrew ≥ 45 mm | release→withdraw latency (rows) | rows after release | gap at first placement row |
|---|---:|---:|---:|---|---|---|
| m1_transport research | 20 (19 usable) | 19 | **19/19** | 13–18 | 17–22 | 4.77–6.49 mm |
| cube_place cohort_a | 64 | 64 | **64/64** | 13–17 | 17–21 | 4.77–6.49 mm |
| student home cohort | 20 | 6 | **2/6** | 1 and 64 | 23–159 | 5.61–47.39 mm |

83 of 84 demonstration episodes satisfy the **registered** endpoint, and the maximum separation they
reach is ≈69–70 mm, i.e. the 45 mm term is cleared with ~25 mm of margin. The duration term is not:
the credited stretch is exactly 5 of the required 5 rows in all 83, and it occupies a median 5.6% of the
episode's frames. So the withdrawal distance is demonstrated with margin, while the withdrawal *duration*
is demonstrated at zero margin.

## 4. What the students actually command after release

`POST_RELEASE_COMMANDS.json` and `UPWARD_COMMAND_MAP.json`. The action channel is read from the trace, so
it is visible even in an episode the runner terminated.

| Cohort | upward-command share after release | downward rows after release | crossed 45 mm |
|---|---|---|---|
| expert (83) | median **0.429**, min 0.409 | median 0, max 0 | 83/83 |
| student 881011 (4 released eps) | **0.000** in all four | 0, 0, 13, 2 | 0/4 |
| student 882051/003 | 0.000 | 25 | crossed at release (47.4 mm), returned to 11.3 mm |
| student 882011/001 (the success) | 0.176 | 0 | 1/1, ended at 72.0 mm |

The upward primitive is not missing from the policies: whole-episode upward-command medians are 0.104
(881011), 0.362 (881021), 0.338 (882031). It disappears precisely at the placement: **5 of the 6 released
episodes contain zero upward commands after release.** And the student's separation at its own placement
row (5.6–10.1 mm in the four 881011 cases) sits inside the expert's own range at that moment
(4.77–6.49 mm), so in the separation coordinate the state is not out of distribution.

## 5. Envelope censoring is downstream, not the cause

`ACTION_ENVELOPE.json`, recomputed as `ee + action[:3] × 8 mm` against the development box
`x 0.13–0.32, y −0.12–0.13, z 0.012–0.21` (`env.py:158-165` raises; the runner records `policy_failure`).

- 4 of the 6 released episodes do command a target below the table plane, exceeded by 0.40–1.88 mm, and
  all four of those are 881011's, at rows 19–69 *after* the release.
- Whole cohort termination kinds: `Action leaves the development workspace` 10, `timeout` 6,
  `Unreachable action target` 3, `success` 1. Expert episodes leave the box in **0 of 84**.
- The direction that kills them is downward (`z-low`), not upward. A retreat in progress would violate
  `z-high` (0.21 m), which never occurs. So the episode is not truncated on its way out; it is truncated
  while pressing into the table, after having emitted no upward command at all.

Reading: censoring is real and must be reported, but it does not rescue the "the endpoint refused a
placement that was about to complete" story. The nearest case is 882051/003: it crossed 45 mm at the
release row itself, then came back down over 159 recorded rows, and its withdrawal-satisfied conjunction
reached 4 of the required 5 rows — a one-row miss, with no envelope death.

## 6. Verification actually performed

- `pytest tests/test_d1_release_retreat_scorer.py -q` → **34 passed** (classifiers, integrity guards,
  real-cohort reproduction of §2).
- Mutation harness `26/26 CAUGHT, survivors: none` — including "blame the FIRST attempt instead of the
  best stretch", which is the defect that produced the original 4:1 reading. Harness source is quoted in
  §7; it loads a mutated copy of the instrument and re-runs the suite fresh per mutant.
- Full lab suite `pytest tests/ -q` → **278 passed, 83 subtests passed** in 57.87 s, taken in a clean
  window (no lab process present, verified by process table).
- `evaluate --help` confirms the flag surface `--run --checkpoint --seeds --spatial --max-seconds
  --purpose --execute`; the exact planned command **without** `--execute` returns
  `__main__.py: error: Research evaluation requires --execute after launch authorization`, which is the
  authorization guard firing, and is the only "run" performed here.
- `RESET_BLOCK_AUDIT.json`: seeds 886001–886016 appear in no dataset bundle attempt list, no run manifest
  and no STATUS file (`clean: true`, `collisions_with_spent: []`).

## 7. Reproduce

Five scripts live in this directory, each relocatable (`LAB = Path(__file__).resolve().parents[2]`) and
each writing only into this directory. All were re-run from their committed copies after being moved.

```bash
cd extensions/manipulation_lab
R=reports/d1_stage06_release_retreat_20260929
PYTHONPATH=src ./.venv-train/Scripts/python.exe $R/_measure_release_retreat.py     # §2, §3, §5
PYTHONPATH=src ./.venv-train/Scripts/python.exe $R/_post_release_commands.py       # §4 upper shares
PYTHONPATH=src ./.venv-train/Scripts/python.exe $R/_upward_command_map.py          # §4 primitive check
PYTHONPATH=src ./.venv-train/Scripts/python.exe $R/_collect_frozen_objects.py      # §1 cost + bindings
PYTHONPATH=src ./.venv-train/Scripts/python.exe $R/_mutation_harness.py           # §6 mutation run
PYTHONPATH=src ./.venv-train/Scripts/python.exe scripts/d1_release_retreat_scorer_20260929.py \
  $(ls -d runs/evaluation/*d1_pool*_home_20260928_001)
PYTHONPATH=src ./.venv-train/Scripts/python.exe -m pytest tests/test_d1_release_retreat_scorer.py -q
PYTHONPATH=src ./.venv-train/Scripts/python.exe -m pytest tests/ -q
```

The mutation harness `_mutation_harness.py` loads a mutated copy of the instrument and re-runs a freshly
imported suite per mutant. Its recorded run is `MUTATION_HARNESS_LOG.txt` in this directory: 26 patterns,
`26/26 CAUGHT`, `surviving mutations: none`.

## 8. What is *not* claimed

- No reliable nominal competence anywhere: the registered endpoint was met by 1 of 20 student episodes
  and by 1 of 5 delivered policies. D1's pool verdicts and the two-pool confirmation are unchanged by
  this pass — pool 2 remains a valid FAIL at 1/3 and 1/12, pool 1 remains technically incomplete.
- No independent-data confirmation: both pools, and this analysis, use
  `datasets/m1_research_20260925_001` and home resets 880300–880303, a reused development profile.
- No threshold was refit. The instrument reads `stable_seconds`, `place_tolerance` and
  `retreat_distance` from the frozen `TaskSpec` and defines no private cutoff.
- §4–§5 are *descriptive* separations on 6 released episodes from 5 policies. They motivate one
  measurement; they do not establish a mechanism across policies, and the number of independent units is
  5, not 20.
