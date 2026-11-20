# HANDOFF — lane act (Devin ACT/S1 reproduction worker)

- Session: https://app.devin.ai/sessions/4e5e14f5aefe41fe92528a8b0de2a861 (devin-4e5e14f5aefe41fe92528a8b0de2a861) — current writer, F4/sensitivity/checkpoint package (third package; also delivered the S1 claims and recovery packages).
- Prior package: session https://app.devin.ai/sessions/2c6a7da21aa34f1fb7c152e56d6765f2 delivered the ACT ledger audit at `2b6261a`.
- Branch: `codex/devin-act`; source SHA `6fb1dc28ce0cda407bce5dbf9a708f285e0db7ad` (main HEAD, verified).
- Lane scope: `devin/work/act/` only. Runtime authority READ_ONLY; live worker NOT_QUERIED; no resubmission, replay, training, GPU, Drive write or external messaging.
- Python: `uv` CPython 3.11.18 at `/home/ubuntu/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11`.

## Checks run and outcomes

| Check | Command | Outcome |
|---|---|---|
| Continuation + evidence | `python3.11 devin/continuation_check.py --lane act --verify-evidence` | PASS — branch `codex/devin-act`, head 6fb1dc2, groups act/papers/s1 verified |
| ACT ledger audit (prior session) | `python3 -B devin/work/act/audit_act_ledger.py` | PASS — 384 rows; 382 accepted (151 SUCCESS/231 FAILURE); 2 UNKNOWN; 0 unexecuted |
| S1 source-audit claims (this session) | `python3 -B devin/work/act/audit_s1_claims.py` | PASS — 81/81 checks; see `AUDIT_S1.md` |
| Recovery measurement package (this session) | `python3 -B devin/work/act/audit_recovery_claims.py` | PASS — 84/84 checks; see `AUDIT_RECOVERY.md` |
| F4 / sensitivity / checkpoint package (this session) | `python3 -B devin/work/act/audit_f4_claims.py` | PASS — 58/58 checks, 6 NOT_RECOMPUTABLE; see `AUDIT_F4.md` |

## Deliverables this package

- `devin/work/act/audit_f4_claims.py` — reproducible offline audit (stdlib only, exit 0 = PASS).
- `devin/work/act/audit_f4_claims.json` — machine-readable output.
- `devin/work/act/AUDIT_F4.md` — report.

Key facts reproduced: F4 stratum (200 rows = 20 roots × 10 learning-intervention arms; H6 9→1 at 6101 = −40pp, 0→0 at 6102, all four new-head TE 0/20 — matching companion supplement.tex S5); twelve primary success counts identical across both manuscripts; scan 683-per-model unmet stratum with async 63/65; D1a teacher screen (4 roots × 5 conds, yaw 20 / position 12 / joint 6); full sensitivity-grid arithmetic (72 rows, missing-component ranges +7.5–40/+7.5–52.5/+17.5–45, floor cell zero, direction persists in unmet stratum); checkpoint chain (evidence files present, revision pdf 9 page objects, pdf_sha256 and source_sha256 match VERIFICATION_SUMMARY).

Prior packages (same session): `audit_s1_claims.py`/`AUDIT_S1.md` (81/81) and `audit_recovery_claims.py`/`AUDIT_RECOVERY.md` (84/84).

## Remaining work / next bounded action

Proposed next task (one of, per R0 direction):
1. ~~Apply the manuscript correction~~ — done by R0 on `codex/devin-r0` @ 9f54211 (operator-authorized; `verify_manuscript.py` cannot run in this clone — pre-existing gap, 134 unvendored provenance receipts).
2. Cross-check remaining secondary claims of `papers/20261031_encoder_reuse_submission` against the same vendored tables (S5/S6 sections beyond the twelve counts), or another bounded package per R0.
3. New bounded task per R0.

S1, later ACT comparison and L1 claims remain distinct; source drafts preserved unchanged. Experimental cost this package: none (offline arithmetic only).
