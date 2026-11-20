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
| pkg6 | Consolidated audit index | — | `AUDIT_INDEX.md` | — | — | index |
| pkg7 | Papers-group claims sweep (provenance.tex digests, all encoder-reuse tables, reproduced_* consistency) | `audit_sweep_claims.py` | `AUDIT_SWEEP.md` | 225 | 8 | 1 finding: `numerical/README.md` manifest-digest drift (cosmetic) |
| pkg9 | Vendored ACT runtime archives act_055–062 (122 episode receipts, NATIVE_COMMIT chains, TRAJECTORY→SCIENCE re-derivation, ACT_HISTORY pack 029–058) | `audit_receipts_claims.py` | `AUDIT_RECEIPTS.md` | 4,304 | 10 | PASS |
| pkg10 | NPZ.tar.gz payloads (244 episode npz, double digest binding, decoded semantic digests) + FORMAL_TERMINAL/BOOTSTRAP/MODEL_LOAD_EVENTS/meta content audit | `audit_npz_terminal.py` | `AUDIT_NPZ.md` | 1,949 | 3 | PASS |

**Totals: 8 audit packages, 6,803 numeric checks + ledger partition/group table, 1 cosmetic finding, 37 cumulative NOT_RECOMPUTABLE flags.**

## Coverage map (what each family covers)

- **ACT 384-contract** — ledger partition (pkg1), final CSV/summary + native spend + dose split + near-miss traces (pkg5).
- **S1 student/diffusion paper** — full `source_audit.json` claim set (pkg2).
- **Component-attainment manuscript** (`papers/20261031_component_attainment_rss2027`) — recovery receipts, paired lost/gained, paired intervals, OPENED_CASES, secondary strata, F4 learning-intervention stratum, sensitivity grid, checkpoint chain (pkg3, pkg4).
- **Strong-model-comparison manuscript** (`papers/20261105_strong_model_comparison`) — every `derived.json` block, all `tables/*.tex` cells incl. 61 `numbers.tex` macros, Wilson bounds, per-checkpoint evals (pkg5).

## Remaining un-audited scope in the act/papers lane (post-pkg10)

Receipt-level evidence now covers **345/384 ledger rows** (287 history-worker
units 029–058 + 58 archive episodes 059–062); the 39 uncovered are the
no-revision rows outside the 11 batch-29 re-commits.

1. Manuscript prose numbers not flowing through `derived.json`/tables —
   spot-checked only; full prose extraction not attempted.
2. `verify_manuscript.py` provenance pass — 134 unvendored Windows-path
   receipts (pre-existing gap; fails on pristine clone).
3. `identity.act_bytes` CONTRACT source; `SMOL_RUN` internals; pi0
   `CHECKPOINT_INDEX.json`.
4. `ACT historical counters` — 48 `C:\Users\…COMMIT.json` sources remain
   unvendored (worker packs carry newer-format commits for revised units).
5. `table_loading.tex` retained-model loading *timings* — MODEL_LOAD_EVENTS
   now verified for loaded-model sets/counts vs episode models; ms timings
   are not recorded in the evidence.
6. Bootstrap redraws (numpy), diffusion curve reduction, development
   internals, figure pixel content. The npz-payload gap is closed (pkg10):
   bytes vendored, digests + content reproduced.
7. EVENTS.jsonl / NEURAL_EVENTS.jsonl / qualification per-event semantics
   — digests verified vs NC.files/raw_files; FORMAL_TERMINAL member-level
   content now verified (pkg10).
8. ROOT_COLLECTION locator and RECOVERY351 referenced docs.
