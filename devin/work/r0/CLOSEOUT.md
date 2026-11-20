# DoAstra Cloud Migration — Final Closeout

Date: 2026-11-20. Branch `devin/closeout-20261120` is the reviewable summary of the
four-lane migration effort. Per instruction it carries only lightweight artifacts:
reports, scripts, manifests and corrected sources — **no large evidence archives**
(`.tar/.tar.gz/.tar.xz` parts stay on the lane branches, indexed by
`devin/evidence/INVENTORY.json`).

## Lane deliveries (all independently re-verified by R0)

| Lane | Branch | Deliverable | Result |
|---|---|---|---|
| A (reproduction) | `codex/devin-a` | A2 evidence reproduction | 51 REPRODUCED / 4 PROVENANCE / 0 gaps; journals digested; mechanism blocks byte-identical |
| B (audit) | `codex/devin-b` | Root audit ledger | 24/64 rows audited (root_01t02, root_02, root_03); feasibility-004..008 confirmed never opened; Colab 2026-11-20 deliveries + ab_b_local_20261110 (383 files) reconciled; full-tree integrity gate PASS |
| ACT (ledger audit) | `codex/devin-act` | ACT archive audit | 7,041 checks, 0 failures; **portable verify_manuscript: 214/214 PASS** — every manuscript number re-derivable offline |
| R0 (coordination) | `codex/devin-r0` | Vendoring + verification | 23/23 DRIVE_INDEX objects pulled + sha256-verified; OAuth refresh-based permanent Drive read path (`devin/tools/drive_token.py`); closeout records |

## Conditional-pilot closeout (this round, user-directed)

- **No new runs** — feasibility-004..008 remain unopened.
- `summarize_conditional_pilot.py` (unmodified, original Windows-tree layout staged)
  re-run over the three independently audited roots →
  `disposition = CLOSE_FEASIBILITY_RECIPE`; 24 verified rows / 64 planned episodes;
  40 cells early-stopped and never executed; observed lease 6,709.4 s.
  Record: `devin/work/r0/CLOSE_FEASIBILITY_RECIPE.json`,
  full output: `devin/work/r0/CONDITIONAL_PILOT_SUMMARY_RERUN.json`.
- Root_03 lease re-derived by B owner from GUARD_DISPATCH + WORKER_OPENED +
  TERMINAL receipts: paid 4,115.08 s ≤ 4,320 cap; active 1,933.95 s ≤ 4,080 cap —
  matches the vendored audit, no ledger correction needed
  (`devin/work/b/root_03/LEASE_CORRECTION.json`).

## Manuscript corrections applied

- `papers/20261105_strong_model_comparison/manuscript.tex` — §77 UNKNOWN roots
  named explicitly.
- `papers/20261031_encoder_reuse_submission/numerical/MANIFEST.json` — README
  digest refreshed (ACT cosmetic finding).
- PDF rebuild: `papers/20261105_strong_model_comparison/main.pdf` (verification
  reported in PR description).

## Drive access

`devin/tools/drive_token.py` mints fresh read tokens from
`$DOASTRA_DRIVE_OAUTH_BUNDLE` (refresh-token bundle; save once as a session/org
secret). Verified end-to-end: refresh → Drive API → byte-level readback.
