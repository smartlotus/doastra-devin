# v2 Design and Pre-Registration — L1_VISUAL_SHIFT_PILOT_V2

Date: 2026-09-28. Parent: `L1_VISUAL_SHIFT_PILOT_V1` (frozen 2026-09-28, protocol digest
`bba838ac665e`). Status: **pre-registered code ready, NOT launched** — v2 training and evaluation
require a new user authorization (`reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V2.json`).

## 1. Why v2 exists

v1 ran exactly as frozen. Its mid-run observation (reports/l1_visual_shift/OBSERVATIONS.md, all
recorded on completed receipts): the frozen step_005000 models on this data are degenerate — C 4401
home 0/100 where N9's *same data* at its registered step_001000 scored 15-18/100, and historical
validation-best models at 5000 updates scored 32-35/100. The r6 charter deliberately froze both
"5000 updates" and "use the final checkpoint"; the development evidence says that combination
destroys the policy on this dataset. The charter also says scientific changes terminate the frozen
protocol and require a separate decision. v2 is that separate decision.

**No v1 outcome is used to pick a winner.** v2 changes ONE pre-registered field, frozen here before
any v2 training exists.

## 2. What changes and what does not

| Field | Change |
|---|---|
| Checkpoint selection | **CHANGED.** Pre-registered rule `validation_best_five_cell_5ep`: evaluate each model at the milestone with the lowest validation_l1 on the five registered validation episodes (the same diagnostic the historical 5000-update recipe used), ties to the earlier step, identical for C and T. Registered alternative `fixed_step_001000` if the user prefers a selection-free rule. |
| Data (24 IDs, bundle, stats) | unchanged |
| Arms, recipe (5000 updates, microbatch 4, accumulate 4, Adam 1e-4, clip 10, warmup 500, cosine over 5000) | unchanged |
| Augmentation operator (8 px replicate-pad crop, p=0.5, private checkpointed RNG, training-only) | unchanged |
| Conditions, matrix (6 models × 5 conditions × 100 resets = 30 cells / 3000 episodes) | unchanged |
| Screens (mean d_G ≥ .05, ≥2 positive pairs, mean d_H ≥ 0, all complete) | unchanged |
| Optimizer seeds / windows | fresh (4404/4405/4406; 150300-150299 disjoint from v1) |
| Budget (24 h cap, same formula, measured prefix + 2× eval scenario) | unchanged |

## 3. Honest caveats (pre-registration obligations)

- The rule was chosen from **development evidence** (N9 and historical runs), not blind to v1's
  partial outcome. This is disclosed, not hidden, exactly as N9's own 1000-step selection was.
- C and T share the rule, so the augmentation contrast stays matched.
- The v1 partial matrix is not a v2 outcome and is not used as one.
- v1 keeps its own final verdict (or, if stopped early, an operator-stop record); v2 does not
  overwrite or reinterpret it.

## 4. Code map (all new files; v1's digest-bound set stays byte-identical)

| File | Role |
|---|---|
| `configs/generalization/l1_visual_shift_v2.json` | derived executable config (pre-registration of the checkpoint rule) |
| `research/generalization/visual_shift_v2.py` | config validation, checkpoint-rule resolution, matrix, freeze, v2 launch gate |
| `scripts/l1_visual_shift_v2_train.py` | one training job; resolves the checkpoint after training |
| `scripts/l1_visual_shift_v2_eval.py` | one cell on the resolved checkpoint (reuses the registered evaluator) |
| `scripts/l1_visual_shift_v2_analysis.py` | V5 with the identical estimands/screens |
| `tests/test_visual_shift_v2.py` | contract tests: rule registry, resolution, refusal paths, matched arms |

v2 reuses the registered trainer, evaluator, workflow durability and the frozen augmentation
operator; it adds no second augmentation implementation.

## 5. Launch sequence (each step needs explicit invocation, none is automatic)

1. `冻结` (new BAT or `python -B -c` prepare) — freeze `runs/l1_visual_shift_<v2 digest>/`.
2. Record `reports/l1_visual_shift/LAUNCH_AUTHORIZATION_V2.json` from the user's instruction.
3. Charged 100-update prefix of the first C/T pair (recipe and denominator stay 5000).
4. Measured forecast; if it does not fit 24 h, stop before the matrix.
5. Six training jobs (serial, one GPU), then the checkpoint resolution, then 30 cells.
6. V5 analysis → verdict under the same four outcomes.

If v1's evaluation is still running when v2 is authorized, v2 waits for it: GPU work stays serial,
and no process of another project is ever killed or preempted.
