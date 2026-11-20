# Planar pushing under four evaluation protocols

Anonymous local research draft, 11 November 2026. `BUILD_RECEIPT.json` identifies the current PDF, `main.pdf` — the act382 content with a §77 correction naming the UNKNOWN roots explicitly, rebuilt with pdflatex (two passes, 10 pages, no warnings). The preceding `main-act382.pdf` and its receipt (`BUILD_RECEIPT_act382_20261111.json`) remain available, as do the earlier ACT112 PDF and its archived build receipt. `main.tex` inputs `manuscript.tex` and `tables/*.tex`. This paper extends the earlier lightweight comparison with a native ACT evaluation (four checkpoints under a frozen 384-unit contract), SmolVLA (pretrained base and a 250-update fine-tune on twelve paired initial states), and π0 (a 5,000-update run on twelve final episodes).

## Status and scope

- This is a descriptive, stratified comparison. It is not a submission, not an independent method confirmation, and not a cross-family ranking.
- Protocols are never pooled. The retained 100-state pool, the 384-unit ACT contract, the SmolVLA paired pilot and the π0 final evaluation use different initial states, training exposure and hardware.
- ACT has 382/384 accepted units, two original UNKNOWN units and zero known unexecuted units. All executable units are complete. The registered analysis requires all 384 valid outcomes; no ACT confidence intervals or hypothesis tests are reported. The SmolVLA pilot has all 12 pairs and returned a registered screen MISS.
- The tables and PDF build run locally on recorded evidence.

## Build snapshot (regenerate before quoting)

- Final ACT results contain 151/382 successes, with 76/190 at home and 75/192 at target X+30 mm. The four checkpoints (24_7101, 24_7102, 96_7101, 96_7102) record 26/94, 30/96, 48/96 and 47/96 successes. All 375 available trajectories are bound to their accepted results; seven historical trajectories remain unavailable.
- Exact formal ACT counters total 249,940 controls, 12,497,000 physics steps and 41,799 neural queries. The 188 recorded cumulative qualification queries are separate. Counts are read from recorded counters, without inferring queries from the chunk interface.
- SmolVLA: base 1/12 (seed 18103011), 250-update candidate 1/12 (seed 18103003); 250 updates, 126 validation forwards.
- π0: 0/12; 8 envelope refusals, 4 timeouts; 11/12 never within 15 mm; minimum 8.648 mm.
- Retained anchors: DDPM100 teacher 71/100, DDIM25 74/100, FTE 50/100 and 41/100, native ACT 34/100 and 33/100.

The ACT evidence set is closed at ACT062. The final CSV retains the original 384-row order, including the two UNKNOWN rows. No scientific runs are needed to rebuild this paper.

## Reproduction

```powershell
python papers/20261105_strong_model_comparison/make_tables.py --act-through 62
python papers/20261105_strong_model_comparison/make_figure.py
python papers/20261105_strong_model_comparison/verify_manuscript.py
python papers/20261105_strong_model_comparison/build_manuscript.py --pdf main-act382.pdf
```

The build reads the following evidence, pinned at ACT062. The provenance table summarizes file digests, with one row per ACT source series. `derived.json` records each full digest and fixes the evidence set consumed by the verifier.

- `reports/three_lines_completion_20261104/act/RAW48_ANALYSIS.json` and `continuation003/SCIENCE029.json` in the same ACT directory.
- Contiguous Root acceptances beginning with `continuation003/ACCEPTANCE030.json`. The build checks the fixed contract, accepted units and preserved UNKNOWN partition.
- `SCIENCE029.json` and later `SCIENCE*.json` rehashes bind trajectory coverage to their matching acceptance receipts. `continuation005/SCIENCE031.json` provides the example of a shifted-state pair.
- `reports/three_lines_completion_20261104/act/final_results/ACT_RESULTS.csv` and `ACT_SUMMARY.json` bind the final ordered records, partition, exact formal counters, original-evidence audit and confirmation restriction. The full original inventories of ACT043–ACT054 were rehashed in a private cloud CPU runtime; stable source bindings and its compact receipt remain under `act/cloud_first/evidence043_054/`.
- SmolVLA `ACCEPTANCE054.json`, its exact run directory, and the complete paired analysis at `reports/three_lines_completion_20261104/smol/final_analysis003/final_pilot_result001/`.
- `reports/three_lines_completion_20261104/pi0/FINAL_BEHAVIOR.csv` and `LOCAL_RECOMPUTATION.json` — π0 final episodes and totals.
- `reports/20261019_l1_envelope_paper_closeout_v1/BEHAVIOR_COMPARISON.csv` — retained 100-state instances.

`verify_manuscript.py` recomputes each quoted aggregate from those files, requires the rendered string in the LaTeX sources, and rejects the paper if any provenance digest no longer matches. `build_manuscript.py` compiles with the local Tectonic engine, checks fonts, overfull boxes and page count, renders every page, and writes `BUILD_RECEIPT.json`.

After the evidence volume changed, the 46 SmolVLA files needed by the manuscript were retrieved from the original terminal version and checked against `ACCEPTANCE054.json`. The restoration receipt lists the recovered files and hashes. [SmolVLA restoration receipt](../../reports/three_lines_completion_20261104/act/recovery_20261107/RESTORED_SMOL054_PAPER_EVIDENCE.json)

## Integrity notes

- The PDF is bound by `BUILD_RECEIPT.json` (PDF SHA-256, page count, per-page render hashes, source hashes, engine hash).
- Table cells are generated, not typed: editing a number in the LaTeX by hand makes `verify_manuscript.py` fail.
- The π0 envelope-refusal termination is treated as a policy failure under the frozen envelope, following the run's own record; it is not reclassified as an infrastructure error.
- ACT panels and tables report counts and descriptive percentages only. Other protocols retain their existing pointwise Wilson summaries. Shared ACT roots and two fixed optimizer seeds do not make the 382 outcomes independent population samples.
- Heavy ACT process archives stay in cloud storage and Drive. Local manuscript builds consume compact accepted evidence and retained small source files; they do not download large archives.
- The retained comparison is an opened September 2026 pool; its rows are descriptive and its six-contrast family was multiplicity-corrected in the earlier manuscript, not here.
- Authors are anonymous; submission, public release and real-robot operations are not authorized.
