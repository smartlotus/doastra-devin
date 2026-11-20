# N6 — Two bounded extensions: spatial-coverage training and a same-data Diffusion replication

Date: 2026-09-18
Authorisation: user requested both experiments on 2026-09-18 08:30 China time ("把 Diffusion 复现和 N6 = 空间覆盖扩展实验都做了"). This authorises preparation up to the manual launch gate; the formal launch itself remains a user action (double-click), as with N3/N4/N5.

## Why these two, and what they answer

The September 17 plan left one bounded extension plus a closure choice. N3/N4/N5 closed the
demonstration-composition and demonstration-count questions on five registered cells. Two gaps
remain, and both can be answered with data already on this machine.

1. **Coverage gap.** `core.conditions()` already defines all 37 spatial conditions
   (home + target/object/joint x xy x ±10/20/40 + target_x_m0517), and the expert dataset
   `runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json` already contains
   **243 accepted episodes (23,055 frames) across those units** (train 168 / validation 38 /
   test 37). But `src/spatial/student_data.py` registers only `CELLS = home + target_x/y_±20`,
   so every student so far (N1 campaign, N2, N3, N4, N5) trained on at most those five cells.
   **198 episodes / 19,274 frames / 32 cells have never entered any training set.**
   N6a asks whether training with object-displacement and joint-displacement cells changes
   behaviour on those axes — the extrapolation axes the research question is actually about.

2. **Architecture gap.** The historical frozen evidence found Diffusion clearly stronger than
   ACT at displaced conditions (goal x +20 mm: 22/100 A0, 29/100 A2, 70/100 Diffusion;
   joint x +20 mm: 13/35/63 per 100), but the plan explicitly recorded that historical training
   was *not* harmonised. N5 measured ACT at 18.9% home success with 8 demonstrations.
   N6b asks whether the same data and the same evaluation protocol give Diffusion a different
   level — i.e. whether the remaining ceiling is data-limited or architecture-limited.

Neither experiment changes the completed runs. Both are new run identities with their own
prepare/manifest/terminal evidence.

## N6a — spatial-coverage arms (ACT)

Manipulated factor: which cells the training pool spans. Train-split episodes per cell are four
for every cell except home, which has 24 (the expert collected home more heavily). All three
arms take the earliest train-split episodes per cell by sorted id, outcome-blind, the same rule
as N5.

| Arm | Cells | Train episodes | Frames | Rationale |
|---|---|---|---|---|
| `tgt5s` | 5 registered cells (home, target_x/y_±20) | 4 per cell = 20 | 1,483 | small-volume anchor |
| `tgt5f` | 5 registered cells | home 24 + 4x4 = 40 | 3,458 | dense home, no new axes |
| `cov13` | 13 cells (+object_x/y_±20, joint_x/y_±20) | 4 per cell = 52 | 3,985 | equal-coverage across axes |

Readings this design supports: `tgt5s` vs `tgt5f` isolates volume at fixed coverage;
`tgt5f` vs `cov13` is the closest available matched comparison of axes (40 vs 52 episodes,
near-matched volume) and additionally tests whether home density can be traded for breadth —
`cov13` deliberately gives home only 4 episodes, which is exactly N5's size-4 dose and therefore
carries its own cross-run anchor. Two optimizer seeds each (4101, 4102) -> 6 students.

Evaluation: 7 conditions (home, target_x_p020, target_y_m020, object_x_p020, object_y_m020,
joint_x_p020, joint_y_m020) x 16 development seeds, initial and final checkpoints
(6 x 2 x 112 = 1,344 episodes). The object and joint conditions are the axes `tgt5*` never saw,
and the evaluation backend applies all three condition kinds natively
(`backend.reset`: target/joint move the sign body, object/joint offset the block start pose,
|delta| <= 0.15 m). The null outcome is publishable: it would bound the coverage claim to the
target axis.

## N6b — same-data Diffusion replication

Manipulated factor: policy class (Diffusion instead of ACT) at the two N5 dose levels that
mattered.

| Arm | Demonstrations | Students |
|---|---|---|
| `d8` | the N5 size-8 nested prefix (same ids) | seeds 4201, 4202 |
| `d24` | the N5 size-24 nested prefix (same ids) | seeds 4201, 4202 |

Training uses the **existing frozen bundle** (`student-data-v1`, five cells, 45 episodes) so the
only difference from N5 is the policy class. Diffusion students use the historical architecture
template (`work/models/so100-pusht-diffusion/config.json`: resnet18 backbone, down_dims
[512,1024,2048], DDPM/100 timesteps, horizon 16, n_obs_steps 2, n_action_steps 6, MIN_MAX state
and action normalisation, lr 1e-4 cosine with 500-step warmup) re-fitted on this project's own
statistics. The 100-step DDPM constraint is also what the evaluation backend enforces.

Evaluation: home x 40 development seeds (85000-85039, disjoint from N5's 84000-84039),
initial and final checkpoints, `diffusion` variant.

## Shared engineering

- One coordinator, one project lock, one TUI, one budget: both groups run as node kinds inside
  `scripts/n6_pipeline.py`.
- GPU discipline unchanged: audit/train/fit strictly serial; evaluations up to `eval_workers = 2`
  concurrently. N6a evaluation jobs and N6b evaluation jobs share the same evaluation pool.
- Identity freeze: configs, resources, source files, the selected episode ids, cache hashes and
  both bundle hashes are hashed into each run's manifest before any GPU work.
- Budget: 8 cumulative active hours, stage caps (train 3 h per run, eval 1 h per node). Disk
  guard 20 GiB (Diffusion checkpoints are ~1 GiB each; interval 1000 keeps two per student).
- Seeds: optimizer 4101/4102 (N6a), 4201/4202 (N6b); evaluation 81000-81015 (N6a, 7 conditions
  x 16 = 112 episodes per checkpoint) and 85000-85039 (N6b, 40 episodes per checkpoint). Both
  ranges are audited against every prior jobs.json and the expert seed list.

## Explicitly not claimed

- No significance claim from two seeds per arm; results are descriptive contrasts.
- Diffusion is refitted on this project's data but keeps the historical *architecture*; that is
  a same-data, same-evaluation replication, not an architecture-controlled experiment.
- Fixed 1000 updates means effective epochs differ between arms where data volume differs.
- A positive coverage result would support "cell coverage matters for these axes", not a general
  remedy claim; a null result would bound the coverage claim, not disprove it.
