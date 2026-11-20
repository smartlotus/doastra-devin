# D1 home-episode failure coding specification

Version: 1 (written before any episode outcome was inspected) · 2026-09-29 · Task L1-CUBEPLACE-D1-CLOSE
Applies to: the 20 home episodes of the five delivered D1 policies.
This document is the coding contract. It was authored from the trace schema and the frozen task
predicate only; no episode outcome, error string, screen value or diagnostic value informed it.

## Inputs actually recorded

Per episode directory `runs/evaluation/<eval_run>/episodes/<index>/`:

- `episode.json`: `success`, `lifted`, `termination`, `steps`, `seed`, `index`, `condition`, `source`,
  `identity`, `trace_sha256`, `error`, `clipped_actions`.
- `trace.npz` arrays, `n = steps` actions and `n + 1` states: `action (n,4)`, `phase (n,)`,
  `time (n+1,)`, `observation.state (n+1,6)`, `object_pose`, `goal_pose`, `ee_pose` (each `(n+1,7)`),
  `linear_speed`, `angular_speed`, `fixed_contact`, `moving_contact`, `table_contact`, `jaw_open`
  (each `(n+1,)`), plus `observation.images.cam_top`/`cam_side`.

Observed before coding, at schema level only: `phase` holds the single value `student_act` in all 20
traces, so **task phase is not a recorded field** and every stage below is derived from recorded
geometry and contact booleans. The five evaluation manifests share one identical `spec`, one
`conditions` list (`home`, delta `[0,0]`), `render = true` and `reset_profile = "default"`.

Frozen constants taken from the evaluation manifest `identity.spec`
(`task = cube_place`, `version = so100-v1-dev`): `control_hz 10`, `max_steps 240`,
`cube_half_size 0.012`, `lift_height 0.03`, `place_tolerance 0.018`, `stable_seconds 0.5`,
`max_linear_speed 0.025`, `max_angular_speed 0.5`, `retreat_distance 0.045`, `max_delta 0.008`.

## Step predicates — identical to `specs.SuccessTracker` for cube_place, evaluated per state i = 1..n

| Name | Definition (all operands from the trace) |
|---|---|
| `finite(i)` | object, goal and end-effector xyz finite, and both speeds finite |
| `contact(i)` | `fixed_contact[i] or moving_contact[i]` |
| `grasped(i)` | `fixed_contact[i] and moving_contact[i]` |
| `elevated(i)` | `object_pose[i][2] >= cube_half_size + lift_height` = 0.042 |
| `lift_event(i)` | `grasped and elevated and not table_contact and finite` |
| `lifted_by(i)` | any `lift_event` at or before i (the tracker's running `lifted`) |
| `planar(i)` | `hypot(obj.x-goal.x, obj.y-goal.y) <= place_tolerance` = 0.018 |
| `supported(i)` | `table_contact and abs(obj.z - cube_half_size) < 0.004` |
| `released(i)` | `jaw_open and not fixed_contact and not moving_contact` |
| `retreat(i)` | `dist(obj.xyz, ee.xyz) >= retreat_distance` = 0.045 |
| `stable(i)` | `linear_speed <= 0.025 and angular_speed <= 0.5` |
| `ready(i)` | `lifted_by[i-1] and planar and supported and released and retreat and stable and finite` |
| `settled` | a run of `ready` of length `>= ceil(stable_seconds * control_hz)` = 5 |

The registered endpoint is `settled`. Recomputed `lifted_by[n]` and `settled` must equal the receipt's
`lifted` and `success`; any mismatch is reported as `RECEIPT_DISAGREES` and the episode is not coded
from either source alone.

## Stage ladder

`first_failure_stage` = the **earliest** stage in this fixed order whose ever-achieved test fails by
episode end. Earliest index, ties impossible because predicates are per-stage.

| Order | Stage | Ever-achieved test |
|---|---|---|
| 1 | `APPROACH_CONTACT` | any `contact(i)` |
| 2 | `GRASP` | any `grasped(i)` |
| 3 | `LIFT` | any `lift_event(i)` |
| 4 | `TRANSPORT` | any `planar(i)` with `i >=` first lift index |
| 5 | `PLACEMENT_ATTEMPT` | any `i >=` first planar-after-lift index with `released(i) and supported(i)` |
| 6 | `PLACEMENT_SETTLED` | `settled` (the registered endpoint) |

An episode that reaches stage 6 is coded `PLACEMENT_SETTLED` with `first_failure_stage = NONE`.
Stage 5 deliberately requires release and support together, because the registered predicate needs
both; a release in mid-air or a placed-but-still-held cube does not satisfy it.

## Competing labels, never discarded

For every stage not achieved, the row also records, from recorded geometry only:
`max_contact` (any contact), `ever_grasped_steps`, `max_grasp_run`, `first_grasp_index`,
`first_lift_index`, `min_object_ee_distance`, `min_planar_distance_after_lift`,
`ever_supported_after_lift`, `ever_released_after_lift`, `best_ready_run`, `final_object_goal_planar`,
`final_object_z`, `action_clipped_count`, `nonfinite_state_count`.
`competing_unachieved_stages` lists **all** unachieved stages, not only the first, so the first-failure
rule does not hide information.

## Separate, never merged

- `termination` (`success`, `policy_failure`, `timeout`, `technical_failure`) and `recorded_error`
  (the receipt's `error` string) are copied verbatim as the environment's own termination note.
  They are **not** used to choose `first_failure_stage`, and no causal claim is derived from them: a
  recorded out-of-workspace or IK-residual message says how the rollout ended, not which manipulation
  stage failed.
- `lifted` from the receipt is a recorded boolean; the derived `first_lift_index` is stated as derived.

## `UNKNOWN`, applied narrowly

| Condition | Coding |
|---|---|
| trace file absent, or its SHA-256 differs from `episode.json.trace_sha256` | `UNKNOWN_TRACE` |
| trace arrays fail the schema/shape checks that `runner.verify_episode` enforces | `UNKNOWN_SCHEMA` |
| predicates cannot be decided because required recorded values are non-finite at the deciding step | `UNKNOWN_NONFINITE` with the index recorded |
| receipt and recomputation disagree on `success` or `lifted` | `RECEIPT_DISAGREES` |

An unknown row is never converted into a stage failure, and never into a success.

## Determinism and limits

Same input, same CSV: no randomness, no wall-clock, no vision, no human judgement, no threshold beyond
the frozen constants above. The ladder order is declared here once and never tuned against results.
This specification labels **where the recorded trajectory last satisfied the prerequisite chain**. It
does not measure intent, does not attribute cause to the policy, and does not claim that any stage is
recorded rather than derived. Episode-to-episode independence is not assumed: the four resets per policy
share one policy, and all twenty share one dataset and one reused development reset profile.
