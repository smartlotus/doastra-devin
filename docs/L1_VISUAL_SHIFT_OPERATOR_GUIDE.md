# L1 Visual-Shift Pilot — Operator Guide

Protocol `L1_VISUAL_SHIFT_PILOT_V1`, protocol digest `bba838ac665e...` (printed in full by 冻结L1视觉位移.bat). Run root `runs/l1_visual_shift_bba838ac665e/`. This guide
covers the two-arm matched comparison of one training-only whole-image translation on the fixed
24-demonstration pool. Nothing here authorizes a launch: a user instruction plus
`reports/l1_visual_shift/LAUNCH_AUTHORIZATION.json` is the only thing that starts work.

## 1. What is running what

| Layer | Path | Role |
|---|---|---|
| Derived executable config | `configs/generalization/l1_visual_shift_v1.json` | the bound recipe, data IDs, seeds, windows, screens and budget |
| Pure transform + private RNG | `research/generalization/visual_shift.py` | frozen operator, 289 offsets, checkpointable PCG64 |
| Torch adapter + trainer hook | `research/generalization/visual_shift_training.py`, `src/spatial/student_train.py` | applies the transform between the `/255` batch and image normalization |
| Pilot coordinator | `research/generalization/visual_shift_pilot.py` | freeze, matrix, budget, launch gate |
| Analysis | `research/generalization/visual_shift_analysis.py` | paired effects and frozen screens |
| Operators | `operations/l1_visual_shift/entry.ps1`, `scripts/l1_visual_shift_*.py` | detached serial worker, monitor, per-job drivers, V5 report |
| Admission evidence | `reports/l1_visual_shift/admission_20260928_114152/` | ADMISSION.md, receipt, 120 border fixtures (rendered, visually unreviewed) |

## 2. The bound experiment

- One historical data pool: the exact 24 training IDs from
  `runs/n9_spatial_response_5703c375964a/TRAINING_SUPPORT_AUDIT.json`, carried in the derived
  config and verified against `runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json`
  (hash `f32c5831…68667`). `configs/student.json` `n`/group-selection fields are never used for
  membership.
- Control C and treatment T share the bundle, the 24 IDs, the train-only state/action statistics,
  the fixed ImageNet image statistics, the sample-index stream (`seed + 10000`), the initial
  parameter hash (identical optimizer seed across arms) and the full 5000-update recipe.
- T adds only the frozen operator: one Bernoulli per sampled example at `p = 0.5`; when enabled,
  each camera independently draws `(dy, dx)` from `[-8, +8]` inclusive, replicate-pads by 8 and
  crops 224×224 from origin `(8+dy, 8+dx)`. Zero is allowed, the identity case is bitwise
  unchanged, no interpolation, no resize, no reflection, no rotation. Action targets, joint state,
  masks and indices are untouched.
- Evaluation and validation never invoke the augmentation. There is no test-time crop averaging.
- Optimizer seeds 4401/4402/4403 (was unused in the named-source census). Evaluation windows
  150000-150099, 150100-150199, 150200-150299 (disjoint from every recorded base).

## 3. Exact BAT commands

Run from the project root by double-click, or the same command in a console. All of them are
read-only until a launch authorization file exists.

| Action | File | Underlying command |
|---|---|---|
| Freeze the matrix | `冻结L1视觉位移.bat` | `powershell -NoProfile -File operations\l1_visual_shift\entry.ps1 -Action Prepare` |
| Launch | `发车L1视觉位移.bat` | `… entry.ps1 -Action Start` |
| Resume | `恢复L1视觉位移.bat` | `… entry.ps1 -Action Resume` |
| Pause | `暂停L1视觉位移.bat` | `… entry.ps1 -Action Pause` |
| Status | `查看L1视觉位移状态.bat` | `… entry.ps1 -Action Status` |
| Monitor (read-only) | `监控L1视觉位移.bat` | `… entry.ps1 -Action Monitor` |
| **Live TUI (recommended)** | `监控L1实时TUI.bat` | `python -B scripts/l1_visual_shift_tui.py` — full-screen dashboard: overall progress bars, per-model training bars with ETA, eval cells folded per model, GPU resources, pause state, technical errors. Strictly read-only; closing it never stops the worker. |
| Charged 100-update timing prefix | see §6 | `scripts/l1_visual_shift_train.py --arm C --seed 4401 --prefix-only` and the T equivalent |

The launch request itself is refused unless all of the following hold:

1. `reports/l1_visual_shift/LAUNCH_AUTHORIZATION.json` exists, has `execution_enabled: true` and
   names the user's instruction.
2. `runs/l1_visual_shift_<digest12>/FREEZE.json` exists and matches the current protocol digest.
3. No other project worker or launch request is active.
4. No `STOP` marker is set (Start only).
5. For evaluation phases, no other GPU work is running.

## 4. What the worker does

Serial by design, one GPU worker at a time:

1. For each of the six frozen training jobs (C/T × 4401/4402/4403), run
   `scripts/l1_visual_shift_train.py --arm <C|T> --seed <n>`, which calls
   `spatial.student_train.train` with the bound recipe and, for T only, the augmentation object.
2. Then its five evaluation cells, `scripts/l1_visual_shift_eval.py --arm … --seed … --condition …`,
   each on that seed pair's own 100-reset window, using the registered evaluator.
3. Then `scripts/l1_visual_shift_analysis.py` for V5.

Durable per-episode commits and the project `STOP` marker make a resume continue from the newest
checkpoint and skip committed nodes. A `Paused` (STOP) is a clean stop, not a failure; the
supervisor records it in `state.json`.

## 5. Monitoring

`监控L1视觉位移.bat` renders protocol digest, models complete/6, cells PASS/30 and every
training/evaluation row from the recorded manifests and gates. It starts, pauses and rewrites
nothing, and it never passes `--launch`, `--start-detached` or `--pause`.

## 6. Timing and launch readiness

`reports/l1_visual_shift/TIMING_AND_LAUNCH_READINESS.md` records the measured retrospective
receipts, the blocked forecast inputs, the seed-blocker census and the exact prefix commands. Read
it before spending on the full matrix.

## 7. The charged 100-update timing prefix

Required because no d24-lineage 5000-update timing receipt exists on disk. It is charged inside
the first seed pair's own 5000 updates, never an extra model:

1. Authorize the prefix explicitly in `LAUNCH_AUTHORIZATION.json` with
   `"authorized_actions": ["timing_prefix"]`.
2. Run only the first C/T pair:
   `scripts/l1_visual_shift_train.py --arm C --seed 4401 --prefix-only`, then
   `scripts/l1_visual_shift_train.py --arm T --seed 4401 --prefix-only`. (The
   `--prefix-only` flag adds the extra step-100 checkpoint and `prefix_state.json` without
   shortening the 5000-update schedule.)
3. The trainer keeps `c["updates"] = 5000` and the cosine denominator at 5000, writes the normal
   1000-step milestones, and additionally writes `checkpoints/step_000100` plus
   `prefix_state.json` with the complete resume state (weights, optimizer, scheduler, sampler,
   python/numpy/torch/cuda RNG and the augmentation RNG).
4. `research/generalization.visual_shift_training.prefix_forecast` reads that receipt and projects
   the full job as `elapsed/100 * 5000 + 5 * checkpoint overhead`.
5. `research.generalization.visual_shift_pilot.cost_forecast` then evaluates
   `1.25*(3*T_C + 3*T_T + T_eval_C + T_eval_T + T_overhead) <= 24 h`. If it does not fit, stop
   before the full matrix, preserve the prefix as a technical stop, and report the measured facts.
   Do not remove controls or seeds and do not raise the cap.

A 100-update prefix yields no efficacy evidence of any kind.

## 8. Budget

24 active GPU/render hours for the whole pilot, 1.25 contingency, model loading, checkpointing,
rendering, retries and prefix overhead included; prefixes counted once inside their own job. At most
one technical retry per unchanged logical job, always the first technically valid completion and
never the better outcome. A cost overrun stops the incomplete pilot, not its clock.

## 9. Verdicts

`PROMISING_CONDITIONAL_SIGNAL` (design a replication, do not launch it), `OBSERVED_TRADEOFF`,
`NOT_WORTH_REPLICATION_AT_THIS_BUDGET`, `TECHNICALLY_INCOMPLETE_OR_INADMISSIBLE`. No fifth
verdict, no post-hoc repair, no amplitude search, no fourth seed, no replacement checkpoint.

## 10. Files written

```
runs/l1_visual_shift_<digest12>/
  FREEZE.json, manifests/TRAINING_JOBS.json, manifests/EVALUATION_CELLS.json
  train_{c,t}_seed<NNNN>/...          (trainer output; scientific model = checkpoints/step_005000)
  eval_{c,t}_seed<NNNN>_<cond>/...    (manifest, jobs, episodes, traces, gate, elapsed)
reports/l1_visual_shift/<digest12>/
  PAIRED_EFFECTS.csv, TRAINING_COMPLETENESS.csv, CELL_COMPLETENESS.csv,
  PILOT_DECISION.json, PILOT_DECISION.md, OUTPUT_HASHES.json
```

Do not create scientific completion receipts from synthetic tests, and never overwrite a historical
immutable artifact.
