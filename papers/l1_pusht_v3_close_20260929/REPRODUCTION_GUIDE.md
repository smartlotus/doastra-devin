# Reproduction guide

What to run, in what order, and what each step can and cannot prove. Everything is offline: no step in
this file trains, rolls out, collects data, or starts a process.

## 0. Environment

| Need | Value on the box that produced this | Why it matters |
|---|---|---|
| Python for analysis and verification | base interpreter (`C:\Users\28389\anaconda3\python.exe`, 3.11) | the adapter and `verify_paper.py` need only stdlib + the repo |
| Python for figures | `C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe` (3.10.20, numpy 2.2.6, matplotlib 3.10.9) | the base interpreter **cannot import matplotlib** here (matplotlib 3.7.2 against numpy 2.4.6 fails with `numpy.core.multiarray failed to import`). This is an environment fact, not a code defect |
| Test path | `PYTHONPATH="src;."` (Windows separator) | `tests/` has no pytest config; without it collection dies on `ModuleNotFoundError: spatial` |
| LeRobot dependency | read-only, as designated | nothing here writes to it |

## 1. Re-verify the run and regenerate the analysis package

```
python -B scripts/l1_visual_shift_v3_analysis.py \
  --run runs/l1_visual_shift_80de56e3de9b \
  --out reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r3
```

Takes a few minutes: it re-hashes 3,000 episode records and 152.8 MiB of `.npz` traces and recomputes
distance and yaw from the arrays. It refuses if `FREEZE.json` is missing, if the run directory name does
not match the frozen digest, or if `--out` is already populated — so it cannot overwrite a delivered
package. That refusal is how `final_analysis_r2/` came to exist beside a preserved `final_analysis/`.

Expected: `verdict NOT_WORTH_REPLICATION_AT_THIS_BUDGET`, `macro_mean_dG 0.023552188552188557`,
`macro_mean_dH 0.0973063973063973`, `pooled_endpoint_minus_control 0.023489932885906062`, completeness
6/6 and 30/30, `discrepancies 0`, `pairing_mismatch 0`, `cost_hours 7.36382`.

## 2. Rebuild the analysis figures

```
"<so101 python>" -B research/audits/visual_shift_repair_20260928/build_v3_figures.py \
  --analysis reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r2
```

Deterministic: re-running reproduces the same three PNG sha256 values recorded in
`FIGURE_BUILD.json` and `FIGURE_HASHES.json`.

## 3. Rebuild this paper's figures

```
"<so101 python>" -B papers/l1_pusht_v3_close_20260929/build_figures.py          # refuses if present
"<so101 python>" -B papers/l1_pusht_v3_close_20260929/build_figures.py --force  # explicit replace
```

The wrapper first checks every table in `_build/` against `OUTPUT_HASHES.json` of the accepted package and
exits if a copy is not byte-identical, then calls the **same** renderer as step 2 (one plotting
implementation, no drift), relocates the output, and asserts that a rebuild reproduces the previously
committed `figure_data/`. It also fails if anything unexpected is left in `_build/`.

Paper figures are byte-identical to the analysis-package figures (same sha256), which is the evidence that
they were visually inspected rather than merely generated.

## 4. Verify every printed number

```
python -B papers/l1_pusht_v3_close_20260929/verify_paper.py
```

Exits non-zero unless all of the following hold:

* d_G, d_H, per-seed effects, intervals, all 30 absolute rates, the pooled contrasts, the cost split and
  the lineage counts are rebuilt from raw counts **without importing the frozen estimator**, and agree
  with `DECISION.json` / `COST_LEDGER.json` / `POOLED_CONTRAST.json`;
* every one of those values appears in `manuscript_en.md` as the literal string it was printed as
  (whitespace-normalized, because markdown prose wraps), with the printed literals hand-copied into the
  script so a number is never checked against itself;
* the instruments are load-bearing: using `attempted` instead of `eligible` moves the endpoint, dropping
  seed pair 4409 moves both the mean and the replication count, all 30 cells bind `step_005000`, and the
  adapter's refusal tests still pass;
* the retired V1 comparison is recounted from `runs/l1_visual_shift_bba838ac665e/eval_*/gate.json`
  (30 gates, 2,980 eligible, 12 successes) rather than quoted from prose.

This script is what found the two reporting defects recorded in
`reports/l1_visual_shift/identity_80de56e3de9b/final_analysis/ERRATA_R1.md`. It failed loudly on the first
version of the package; the run log of that failure is the provenance of the correction.

Result file: `NUMERICAL_VERIFICATION.json` (`failures: []` when clean).

## 5. Tests

```
python -B -m pytest tests/test_visual_shift_v3_analysis.py -q          # 19 tests, synthetic fixtures
PYTHONPATH="src;." python -B -m pytest tests/ -q                        # whole suite
```

Whole suite on this box at delivery: **706 passed, 21 failed, 12 skipped**. The 21 are reported, not
suppressed: 20 in `tests/test_n9_spatial_acceptance.py` (pre-existing; `.gitignore:9` removed
`training_state.pt`, so `verify_checkpoint` cannot pass here) and 1 in `tests/test_n6_chain.py` whose
busy-GPU assertion is unreachable while free disk (3.0 GiB) is below the registered 5 GiB floor that
`launch_stage` checks first. Neither touches any number in this paper.

All fixtures in the adapter test file are fabricated and labelled as such; none reads a real run
directory.

## 6. What is *not* reproducible from this package

* **The run digest on a fresh clone.** `protocol_digest` binds working-tree bytes and the repo has
  `core.autocrlf=true` with no `.gitattributes`, so checkout line endings change the digest. The byte
  archive for the earlier identity is at
  `reports/l1_visual_shift_v3_source_snapshot_20260928T152742Z/`.
* **Any re-execution of training or rollouts.** Not authorized by this document, and no command here
  starts one.
* **The 3,000 per-episode traces via git.** Trajectory payloads are excluded from version control by
  project policy; they exist only on the machine that ran the campaign.

## 7. Reading order

`manuscript_en.md` → `CLAIM_LEDGER.csv` → `DATA_LINEAGE.csv` → `EXPOSURE_LEDGER.csv` →
`NUMERICAL_VERIFICATION.json` → `LIMITATIONS_AND_NEGATIVE_RESULTS.md` → `SOURCE_HASHES.json`.
The authoritative evidence package remains
`reports/l1_visual_shift/identity_80de56e3de9b/final_analysis_r2/`.
