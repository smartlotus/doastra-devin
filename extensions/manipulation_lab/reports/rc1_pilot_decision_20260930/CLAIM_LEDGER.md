# RC1 pilot claim ledger — the preregistered negative result

Protocol `L1_RC1_LOCAL_CONSISTENCY_PILOT_V1` · decided 2026-10-01 · parent: the L1 model
master plan §5.3/§7.1 · decision record: `RC1_PILOT_DECISION.json` (this directory) ·
spec: `../../reports/l1_model_master_20260929/m05_design/` (PAIR_VALIDITY_SPEC,
RC1_PROTOCOL_DRAFT, RC1_NOVELTY_GAP).

## Registered outcome

**`CLOSE_CANDIDATE_NEGATIVE_RESULT`** — the expert-validity-weighted local consistency
candidate lost to both of its preregistered controls:

| Comparison | mean shifted gain dG | per-seed dG |
|---|---:|---|
| VALIDITY_WEIGHTED vs BC | **−7.25 pp** | qa −0.0 pp, qb −14.5 pp |
| UNIFORM_CONSISTENCY vs BC | **−7.25 pp** | — |
| home effect (WEIGHTED vs BC) | −0.0 pp mean | qb −20.0 pp |

Headline fact: **VALIDITY_WEIGHTED produced 0 successes in 600 episodes**; UNIFORM likewise
0/500. The only student in the entire pilot with any success is a **BC-arm** member
(bc_885001_qb: 32/125, concentrated on joint_x_−1 — 20/25 = 80%). All 12 students trained
to step_005000 under identical recipes, data, and batch composition; τ = 7.52 mm and λ = 3.0
were frozen before the read by the preregistered calibration.

## Claims this licenses

1. The preregistered negative: on this task, with real executed expert pairs, equal data and
   compute, the expert-validity-weighted consistency term **did not help and measurably
   hurt** relative to plain BC (and matched the uniform variant at zero).
2. Closing the RC1 candidate for this version — per the plan's own rule: "不优于同数据强
   基线时应明确否决方法贡献". No ablation is owed to a candidate that lost to both controls.
3. A recorded calibration lesson: λ selected by validation L1 (3.0, the grid's lowest L1)
   coincided with zero closed-loop successes — another proxy-vs-endpoint disconnect, kept
   with the evidence.

## Claims this does NOT license

- **Not** "consistency losses never help": one task, two queues, two seeds, one λ grid, one
  EE-position reconstruction; the sample cannot carry a general anti-claim.
- **Not** an explanation: why the weighted term hurt (optimization interference vs pair
  noise vs the λ choice) is unmeasured here; the negative is preregistered, the mechanism
  is not diagnosed.
- **Not** an import of the PushT RC0 result (which passed its screen on a different task
  and representation); cross-task claims remain blocked in both directions.

## Integrity notes

- 1,800 spatial episodes (12 models × 125) + 300 home-pilot episodes; every model trained to
  step_005000 under identical recipes; bc_885002_qb's spatial evaluation is incomplete at
  118/125 (lab budget contract exhausted; the 7 missing episodes are all joint_y_+1) —
  recorded per plan §11.4, never extended.
- τ, λ, alignment rule, seeds, reset windows, and the gate were bound before any model
  result; nothing was refit after the read.
- The collection itself was clean: 112/112 recorded expert attempts (±10 mm joint
  translations) passed the lab's `verify_episode`; the pairing defect analysis (median
  ~7.5 mm EE-translation defect, only 2–8 % faithful pairs) independently supports the
  plan's premise that global symmetry does NOT hold for this setup — the candidate failed
  on usefulness, not on premise.
