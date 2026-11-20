# L1 PushT corrected-contract visual-shift pilot — evidence package

Task: `L1-PUSHT-V3-CLOSE` closure, packaged under Stage07 rules.
Identity analysed: `80de56e3de9b` (`runs/l1_visual_shift_80de56e3de9b`).
Output type: **empirical pilot + technical audit**, reporting a **declined investment**, not an
inferential negative and not a method claim.

## Headline

| | |
|---|---|
| Verdict | `NOT_WORTH_REPLICATION_AT_THIS_BUDGET` |
| Registered endpoint d_G | **+2.3552 pp** vs a frozen **+5 pp** gate |
| Descriptive interval | [−2.36, +7.07] pp — spans zero *and* the gate |
| Home gain d_H | +9.7306 pp, [+5.92, +13.54] (descriptive, not the endpoint) |
| Screens | 5 of 6 pass; the endpoint screen fails |
| Cost | 7.36382 h of a 24 h cap, both components measured |
| Engineering result | repaired contract: 767/2,980 successes vs 12/2,980 under the defective run |

## Files

| File | What it is |
|---|---|
| `manuscript_en.md` | the report: abstract, methods, results, discussion, limitations, figure captions |
| `CLAIM_LEDGER.csv` | 17 claims × 12 columns: statement, task, scope, observed/inferred, counts, denominator, source path+hash, exposure, assumptions, permitted wording, limitation |
| `DATA_LINEAGE.csv` | 14 rows separating generation attempts, accepted demos, training/validation IDs, excluded IDs, optimizer seeds, eval resets, and the absence of cohorts |
| `EXPOSURE_LEDGER.csv` | 9 events recording when each outcome became selectable, including the estimator's pre-registration commit and the closure's own knowledge of the expected value |
| `NUMERICAL_VERIFICATION.json` | every printed number recomputed by a second arithmetic path, plus load-bearing refusal checks |
| `verify_paper.py` | the script that produces the above; exits non-zero on any drift |
| `build_figures.py` | renders the three figures through the one canonical renderer, bound to accepted table hashes |
| `figures/`, `figure_data/` | the rendered PNGs and the exact tables plotted |
| `REPRODUCTION_GUIDE.md` | commands, environment facts, what is and is not reproducible |
| `LIMITATIONS_AND_NEGATIVE_RESULTS.md` | authoritative limitation list |
| `SOURCE_HASHES.json` | hashes of every cited input and every delivered output |
| `FIGURE_BUILD.json` | figure provenance and the byte-identical rebuild proof |
| `_build/` | copies of the accepted analysis tables, hash-checked before use |

## Relationship to the analysis package

The authoritative evidence remains `reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r2/`.
This directory is the reporting layer over it, not a second source of numbers.

The first delivery of that package (`final_analysis/`) is preserved byte-for-byte with `ERRATA_R1.md`,
which records two reporting defects found by `verify_paper.py` while assembling this paper: a pooled
quantity labelled as the shifted endpoint that actually included the home cells, and one mis-transcribed
per-seed value. **No decision number changed.**

## Boundaries

No training, rollout, collection or process control was performed or is authorized here. Nothing is
published or released. S1 (`papers/20260922_nature_structure/`) is a separate completed manuscript and is
neither modified nor reopened by this package. No claim of independent-cohort effectiveness, cross-task
transfer, architecture comparison, novelty, or journal acceptance is made.
