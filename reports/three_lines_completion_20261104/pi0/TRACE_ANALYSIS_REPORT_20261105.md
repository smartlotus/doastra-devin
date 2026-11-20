# Pi0 raw evidence analysis — 5 November 2026

Scope: local raw files under `C:\Users\28389\Desktop\doastraforgpt\reports\three_lines_completion_20261104\pi0\raw` plus the existing closeout `TERMINAL.json` and `CHECKPOINT_INDEX.json` used only as small index inputs. No model inference, retraining, replay, provider call, or modification of raw files was performed.

## Integrity and coverage

- All 40 files from `GET_ONLY_INVENTORY.json` are present. The 36 evaluation files have known manifest bytes/SHA-256 and match. The four training/ledger files were listed with unknown size/hash in the original inventory; their observed sizes are recorded in `RAW_HASH_AUDIT_20261105.json` rather than treated as hash failures.
- `METRICS.jsonl` has exactly 5,000 unique updates, numbered 1 through 5,000.
- `CALLS.jsonl` has two attempts: fresh updates 1–4,000 and resume updates 4,001–5,000. The resume log contains 1,000 optimizer boundaries; no optimizer-reset causal claim is made.
- The closeout index remains `SCIENCE_PHASES_DURABLE_PENDING_FINAL_HOST_CLOSEOUT`; live release is still not proven.

## Training and resume observations

The first 250-update window (updates 1–250) has loss median 0.562179; the first 50 records after the resume boundary at 4,001 have loss median 0.331318. The corresponding first-window and resume-window gradient-norm medians are 15.1657 after resume and 37.1802 at the initial boundary. These are descriptive windows with different training phases; they do not identify a reset cause.

## Final evaluation behavior

There are 12 valid failure rows: 8 envelope refusals and 4 timeouts; success remains 0/12. Across them: 7188 executed controls, 1206 policy queries, 8 first illegal proposals, and 144 controls marked as contact-positive. The reducer reports 11/12 episodes whose closest observed position remained outside the 15 mm threshold; 1/12 reached it at least once, and no episode recorded a simultaneous position-and-yaw success hit.

The strongest near-approach is root2036306005/target_x_p030: minimum position error 8.648 mm, but yaw error at that closest state was 32.05 degrees; it later ended at 126.238 mm and 16.154 degrees before envelope refusal. Root2036306004/home ended with yaw error 2.961 degrees but position error 188.053 mm and timed out. These observations separate positional arrival from final orientation, but do not distinguish contact, action semantics, representation, optimization, or distribution shift as the cause.

First refusal actions are now measurable: the reducer records the offending dimension and float32 excess for each refusal. Refusals remain valid policy failures under the frozen envelope; they are not converted into infrastructure errors.

## Files produced

- `LOCAL_TRACE_ANALYSIS_COMPLETE_20261105.json`: complete reducer output with fixed 250-update windows, attempt-boundary windows, and all 12 episodes.
- `RAW_HASH_AUDIT_20261105.json`: all 40 raw-file sizes/SHA-256 and explicit unknown-manifest handling for training files.
- `TRACE_SUMMARY_20261105.json`: compact machine summary.

The next useful scientific action is to preserve this trace evidence and decide whether a small, separately frozen diagnostic should target envelope/action semantics or contact/approach behavior. Another full training run is not justified by this evidence alone.
