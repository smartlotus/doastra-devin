# AUDIT_INDEX — consolidated index of lane-`act` offline audits

Lane: `act` · Branch: `codex/devin-act` · Session: `devin-4e5e14f5aefe41fe92528a8b0de2a861`

Every audit is offline, stdlib-only, `exit 0 = PASS`, and writes a sibling
`.json`. "NOT_RECOMPUTABLE" entries are recorded, never failed — they mark
claims whose inputs the portable clone does not vendor.

## Claim families

| # | Claim family | Script | Report | Checks | NOT_RECOMPUTABLE | Status |
|---|---|---|---|---:|---:|---|
| pkg1 | ACT registered ledger (384 rows: partition, accepted outcomes, group table) | `audit_act_ledger.py` | `AUDIT.md` | partition + group table + 8 cross-checks | 0 | PASS (prior session 2c6a7da2 @ 2b6261a) |
| pkg2 | S1 `source_audit.json` claims (25,500 records, McNemar/Holm, region macros) | `audit_s1_claims.py` | `AUDIT_S1.md` | 81 | 4 | PASS |
| pkg3 | Recovery measurement package (480 receipts, paired transitions, intervals, OPENED_CASES, secondary strata) | `audit_recovery_claims.py` | `AUDIT_RECOVERY.md` | 84 | 0 in summary (NPZ digests, bootstrap draws, grid covered separately) | PASS |
| pkg4 | F4 stratum + sensitivity grid + checkpoint chain | `audit_f4_claims.py` | `AUDIT_F4.md` | 58 | 6 | PASS |
| pkg5 | SmolVLA pilot + pi0 comparison line (derived.json, identity_table.py, tables/*.tex) | `audit_smol_claims.py` | `AUDIT_SMOL.md` | 102 | 6 | PASS |

**Totals: 5 packages, 325 numeric checks + ledger partition/group table, 0 failures, 16 NOT_RECOMPUTABLE flags.**

## Coverage map (what each family covers)

- **ACT 384-contract** — ledger partition (pkg1), final CSV/summary + native spend + dose split + near-miss traces (pkg5).
- **S1 student/diffusion paper** — full `source_audit.json` claim set (pkg2).
- **Component-attainment manuscript** (`papers/20261031_component_attainment_rss2027`) — recovery receipts, paired lost/gained, paired intervals, OPENED_CASES, secondary strata, F4 learning-intervention stratum, sensitivity grid, checkpoint chain (pkg3, pkg4).
- **Strong-model-comparison manuscript** (`papers/20261105_strong_model_comparison`) — every `derived.json` block, all `tables/*.tex` cells incl. 61 `numbers.tex` macros, Wilson bounds, per-checkpoint evals (pkg5).

## Remaining un-audited scope in the act/papers lane

1. `provenance.tex` digest cells — series digests over vendored files are
   recomputable (pkg7 target).
2. `papers/20261031_encoder_reuse_submission` — claims beyond the pkg4
   §S5 cross-check (companion supplement sections, its own tables).
3. Manuscript prose numbers not flowing through `derived.json`/tables
   (e.g. inline percentages in `manuscript.tex`/`supplement.tex`).
4. Structural gaps already flagged: `verify_manuscript.py` (134 unvendored
   provenance receipts), `identity.act_bytes` CONTRACT source,
   `SMOL_RUN` internals, pi0 `CHECKPOINT_INDEX.json`, figure pixel
   content, NPZ raw passes, bootstrap draws.
