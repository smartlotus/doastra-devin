# ACT ledger offline audit (lane: act)

Base: `6fb1dc28ce0cda407bce5dbf9a708f285e0db7ad` (main HEAD, verified).
Branch: `codex/devin-act`. Scope: `devin/work/act/` only. Read-only; no provider, GPU, Drive or replay.

Reproduce (Python 3.11+, stdlib only):

```bash
python3 -B devin/work/act/audit_act_ledger.py   # writes audit_act_ledger.json, exit 0 = PASS
```

## Result: PASS

Source: `reports/three_lines_completion_20261104/act/final_results/ACT_RESULTS.csv` — 384 rows, 384 unique registered IDs, no duplicates.

| Partition | Count |
|---|---:|
| Registered | 384 |
| Accepted (SUCCESS/FAILURE) | 382 |
| Original UNKNOWN (`UNKNOWN_OPEN_NO_REPLAY`, source `ORIGINAL_UNKNOWN_NO_REPLAY`) | 2 |
| Known unexecuted (NOT_RUN / INVALID_INITIAL / missing / duplicate / foreign) | 0 |

Accepted outcomes: **SUCCESS 151, FAILURE 231** — matches `ACT_SUMMARY.json` and the published report table.

## Reproduced group arithmetic

| Group | Registered | Accepted | Success | Failure | UNKNOWN |
|---|---:|---:|---:|---:|---:|
| model:24_7101 | 96 | 94 | 26 | 68 | 2 |
| model:96_7101 | 96 | 96 | 48 | 48 | 0 |
| model:24_7102 | 96 | 96 | 30 | 66 | 0 |
| model:96_7102 | 96 | 96 | 47 | 49 | 0 |
| condition:home | 192 | 190 | 76 | 114 | 2 |
| condition:target_x_p030 | 192 | 192 | 75 | 117 | 0 |
| model_condition:24_7101/home | 48 | 46 | 13 | 33 | 2 |
| model_condition:96_7101/home | 48 | 48 | 25 | 23 | 0 |
| model_condition:24_7102/home | 48 | 48 | 17 | 31 | 0 |
| model_condition:96_7102/home | 48 | 48 | 21 | 27 | 0 |
| model_condition:24_7101/target_x_p030 | 48 | 48 | 13 | 35 | 0 |
| model_condition:96_7101/target_x_p030 | 48 | 48 | 23 | 25 | 0 |
| model_condition:24_7102/target_x_p030 | 48 | 48 | 13 | 35 | 0 |
| model_condition:96_7102/target_x_p030 | 48 | 48 | 26 | 22 | 0 |

Every cell matches `ACT_RESULT_REPORT.md` and `papers/20261105_strong_model_comparison/derived.json`. Recorded costs summed from the CSV equal `exact_recorded_costs` (controls 249,940; physics_steps 12,497,000; neural_queries 41,799 across 382 episodes). Trajectory coverage: 375 rows (7 historical accepted episodes without retained trajectories, as reported).

## UNKNOWN exclusions vs. the paper's confirmation claim

The two UNKNOWN rows are `2036103200/home/24_7101` and `2036103204/home/24_7101` — both confined to the single cell **home × dose-24 × seed-7101** (46/48 accepted there). Every other cell, including all 192 shifted-state rows, is complete.

The paper's claim — "the registered analysis requires all 384 valid outcomes for confirmation" so "no ACT confidence intervals, hypothesis tests or confirmatory effect estimates" — is **consistent** with the ledger: `confirmatory_statistics_allowed=false`, `registered_confirmation=UNAVAILABLE_REQUIRES_ALL_384_VALID_OUTCOMES`. The exclusion is narrower than the claim's surface suggests (one cell of 14, not scattered), so descriptive cell counts elsewhere are unaffected; confirmation remains correctly withheld because the frozen contract binds the 384 denominator.

## Proposed manuscript correction (evidence-based)

`papers/20261105_strong_model_comparison/manuscript.tex` §"ACT: frozen 384-unit contract" currently reads:

> "The two original UNKNOWN outcomes are preserved and were not replayed."

Proposed exact replacement:

> "The two original UNKNOWN outcomes — roots 2036103200 and 2036103204, both in the home, dose-24, seed-7101 cell, which is therefore 46/48 complete — are preserved and were not replayed; all other cells are complete."

Rationale: names the affected cell and bounds the exclusion; consistent with line 54's "two original home outcomes at dose 24 and seed 7101" and with the verified ledger. Not applied — manuscript edits are outside this lane's write scope.
