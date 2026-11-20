# Future reset allocation review — 2026-10-15

## Observed implementation

`research/skill_recovery/rollout.py::materialize_dev_resets` accepts an explicit `base_seed`, increments sequentially, applies a fixed physical validity rule, and can write `RESETS_MATERIALIZED.json` before paired evaluation. `research/skill_recovery/common.py` records `DEV_RESET_BASE = 20261301` and `FINAL_EVAL_RESET_BASE = 20261201`; the helper rejects using the final-evaluation base as the development base.

This is useful allocation machinery. It provides a deterministic candidate list and a pre-evaluation receipt. It does not certify that the window is independent of the current L1 history, upstream training data, model selection, failed attempts, external records, or physical-state identity across simulator versions.

## Required changes before future confirmation use

- Bind the candidate base and exact materialized list in a new contract before any model evaluation.
- Reconcile the complete list against the current 105-ID historical exclusion set, the upstream training/source manifests, opened development pools and model-selection records.
- Bind task/simulator/version identity and the reset-to-initial-state mapping used to generate the receipt.
- Freeze the candidate and matched control checkpoints before materialization is opened to outcome inspection.
- Keep a separate old-coupled retention pool and predeclare its damage rule.
- Preserve the materialization receipt even when a candidate is later rejected by the validity rule; do not silently refill from a more convenient interval.

## Current disposition

`DEV_RESET_BASE` and `FINAL_EVAL_RESET_BASE` are implementation facts, not an authorization or a qualified independent pool for this L1 study. No base seed, reset, simulator qualification or rollout is selected by this document. Any future use requires a separate contract and explicit authorization.
