# C01 claim ledger — what the registered read does and does not license

Protocol `C-NOMINAL-SUPPORT-V1` (V1.1) · decided 2026-09-30 · decision record:
`C01_DECISION.json` · cost: 0.706 active h against the 2.0 h cap.

## Registered outcome

**`CLOSE_DATA_SUPPORT_ROUTE`** — the gate failed on both prongs:

| Model | Fresh home resets | Full successes | Lifts (descriptive) |
|---|---:|---:|---:|
| SMALL13 seed 883101 | 50 | **0** | 10 |
| SMALL13 seed 883201 | 50 | **0** | 0 |
| MERGED77 seed 883101 | 50 | **0** | 0 |
| MERGED77 seed 883201 | 50 | **0** | 0 |

All 200 episode receipts verified (trace hash == receipt hash; progress fields agree with
episode-level counts). Note: SMALL13_883201's evaluation ran under attempt `_002` — its
first training attempt (`_001`, 19 s, `[Errno 22] Invalid argument` during a duplicate-driver
window) is preserved as evidence and the unit was retried fresh per the lab's rule that a
FAILED run is not resumable.

## Claims this licenses

1. Stating the bounded negative: at the frozen 10,000-update recipe, with deliberately
   unscreened optimizer seeds, the registered full-task endpoint, and fresh home resets
   890000–890199, **neither the 13-pool nor the 77-pool support produced any full-task home
   success** (0/200 across four students).
2. Closing the data-support route for CubePlace at this version: no collection toward 500
   episodes, no metric relabelling, no threshold refit — per the frozen spec's own failure
   branch.

## Claims this does NOT license

- **Not** "more demonstrations never help": two unscreened seeds per arm, one recipe, one
  lab environment; the sample and protocol cannot carry that general claim.
- **Not** a comparison of pool quality: with both arms at 0/50 the support effect is
  unmeasurable by construction; the lift asymmetry (10/50 small vs 0/50 merged) is
  descriptive noise, not evidence, and is reported as such.
- **Not** a CubePlace spatial pilot: the plan grants that only on a pass (§8.2), which did
  not happen; the PushT EE_REL result must not be imported as a CubePlace claim.
- **Not** a training-chain failure: trainings all reached step_010000 within budget
  (0.706 h total); the students simply did not acquire the full task at this recipe as
  unscreened seeds — consistent with D1's 1/20 home picture, where even *screened* candidates
  reached only 1/20.

## Consistency note with prior evidence

D1 delivered students achieved 1/20 home episodes **with** the deep-band screen and its
candidate pre-selection; C01 deliberately removed screening ("no early-loss screening" is
a bound condition) and observed 0/200 with fresh resets. The two reads are consistent: full
CubePlace competence at this recipe is rare and cannot be read off proxy windows.
