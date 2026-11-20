# HANDOFF — lane act (Devin ACT/S1 reproduction worker)

- Session: https://app.devin.ai/sessions/4e5e14f5aefe41fe92528a8b0de2a861 (devin-4e5e14f5aefe41fe92528a8b0de2a861) — current writer, SmolVLA/pi0 comparison package (fifth package; also delivered the S1 claims, recovery, and F4 packages).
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
| SmolVLA/pi0 comparison package (this session) | `python3 -B devin/work/act/audit_smol_claims.py` | PASS — 102/102 checks, 6 NOT_RECOMPUTABLE; see `AUDIT_SMOL.md` |
| Consolidated audit index (this session) | `devin/work/act/AUDIT_INDEX.md` + `audit_index.json` | done — 5 packages, 325 numeric checks + ledger table, 0 failures, 16 flags |
| Papers-group claims sweep (this session) | `python3 -B devin/work/act/audit_sweep_claims.py` | 225 checks, 1 finding, 8 NOT_RECOMPUTABLE; see `AUDIT_SWEEP.md` |
| ACT runtime archive receipts (this session) | `python3 -B devin/work/act/audit_receipts_claims.py` | PASS — 4,304 checks, 10 flags; see `AUDIT_RECEIPTS.md` |
| NPZ payloads + terminal/meta content (this session) | `python3 -B devin/work/act/audit_npz_terminal.py` | PASS — 1,949 checks, 3 flags; see `AUDIT_NPZ.md` |
| Portable verify_manuscript + RECOVERY_NPZ (this session) | `python3 -B devin/work/act/verify_manuscript_portable.py` + `audit_recovery_npz.py` | VERDICT PASS 214/214 + 24/24 PASS, 2 flags; see `AUDIT_PKG11.md` |
| Cumulative flag sweep (this session) | `python3 -B devin/work/act/audit_flag_sweep.py` | PASS — 86 checks, 0 failures, 7 flags; see `AUDIT_PKG12.md` |

## Deliverables this package (pkg12)

- `devin/work/act/audit_flag_sweep.py` — flag-sweep audit (stdlib only, exit 0 = PASS).
- `devin/work/act/audit_flag_sweep.json` — machine-readable output.
- `devin/work/act/AUDIT_PKG12.md` — report + flag disposition.
- `devin/work/act/AUDIT_INDEX.md` + `audit_index.json` — pkg12 row; remaining scope = 7 clone-limited flags.

pkg12: 86 checks, 0 failures. EVENTS.jsonl decoded (counts = merged event-kind + resource tally; served_action == RESULT.steps; entered/returned balanced; native_reservation charged monotone). 8-archive qualification chain terminates at 188 == ActQualificationQueries; scope/inheritance/spent binding verified; NEURAL_EVENTS per-line checked (chunk 16, valid all-true, 64-hex obs sha, inference_s>0). All ~40 testable temporal_events columns re-derived exactly from vendored dxy/yaw arrays on 480/480 episodes (thresholds dxy<=15mm, |yaw|<=5deg). 244 episode npz parse, uniform uint8 224x224x3. SMOL_RUN internals verified (promote=false, paired 12, successes 1/12+1/12, validation 126 rows, closed250); all 6 SMOL_RUN provenance rows resolved (4 file digests exact; 2 dir members verified, digest composition not evident). ACCEPTANCE054 + ANALYSIS shas verified. recovery351 docs: 295 files, scope-bound. 39 no-revision rows documented as unexecutable-by-construction.

Flag disposition: 19 of the 39 recorded flag entries resolved (pkg10–pkg12 evidence rounds); remainder consolidated to 7 clone-limited flags (table_loading ms timings, bootstrap draws, figure pixels, prose numbers, PyMuPDF visual, ambiguous npz columns, dev-pool internals/manifests/correction_mae/ROOT_COLLECTION).

Prior package (pkg11), (pkg10) details below.

- `devin/work/act/audit_npz_terminal.py` — reproducible offline audit (stdlib only, exit 0 = PASS).
- `devin/work/act/audit_npz_terminal.json` — machine-readable output.
- `devin/work/act/AUDIT_NPZ.md` — report.

pkg10: NPZ.tar.gz verified against INVENTORY (sha256 + bytes), 244 npz consumed; every episode PIXELS/INITIAL_PIXELS double-bound to NATIVE_COMMIT.files and acceptance raw_files digests; semantic digests decoded and reproduced for all 122 episodes (initial_pixels_sha256 = sha256 of concatenated .npy payloads; initial_sha256 = sha256 of canonical sort_keys INITIAL.json); npy headers |u1 (224,224,3) uniform; PIXELS.initial_* == INITIAL_PIXELS member payloads; OPEN/OPEN_NATIVE binding checked. FORMAL_TERMINAL.tar: NATIVE_TERMINAL.archive {sha256,bytes} binds it for all 8 archives and all 176 members are byte-identical to extracted files; history terminal.tar.bin (055-058) == FORMAL_TERMINAL bytes. MODEL_LOAD_EVENTS loaded-model set == per-archive episode model set; meta JSON (ENTRY_EXIT/ADMISSION/LIFECYCLE/CLI_RESTORE) content-verified; BOOTSTRAP.log uniformly empty.

Prior package (pkg9):

pkg9: EVIDENCE.tar.xz reassembled (sha256 verified vs INVENTORY.split_blobs) — `devin/work/act/audit_receipts_claims.py` + `.json` + `AUDIT_RECEIPTS.md`; 8 archives map 1:1 to ACCEPTANCE055–062; all non-npz raw_files bytes+digests match (npz excluded by design, flagged). 122 episodes: NATIVE_COMMIT chains, RESULT_NATIVE↔RESULT binding, ledger outcome/success/counters equality, and full TRAJECTORY→SCIENCE re-derivation (min/final dxy+yaw, position_ever ≤15mm, orientation_ever ≤5°, sustained first_joint_hit, success=joint, steps==hit). ACT_HISTORY pack: 120 payload digests verified, 30 acceptance payloads byte-identical to vendored, scope qualification cursor 52+4(n−29), worker commit-chain semantics reproduced (287 units, first-seen == native_revision).

Finding (real discrepancy, cosmetic): `numerical/README.md` sha256 drifted from `MANIFEST.json`'s recorded digest — README edited after manifest generation; all data/code file digests match.

pkg7 reproduced: all 23 provenance.tex digest cells (14 file + 2 vendored series digests over 33 SCIENCE + 33 ACCEPTANCE files); every encoder-reuse table cell — table_results (k/n/Wilson/params/p50-p95 from raw warm_ms), table_act_results (34/33, 51.55 M), all 15 outcomes.csv contrasts + 6 ACT contrasts with exact McNemar + per-family Holm recomputed, act_failures position-only split 10/9, act_costs 4 serving profiles, sampler/robot/encoder-control rows; reproduced_development 12 counts; diffusion 1184-row behavior + 4 paired seed contrasts + mean/sd; MANIFEST counts and file digests.

Prior deliverable (pkg6): `AUDIT_INDEX.md` + `audit_index.json`.

pkg5 reproduced every `derived.json` block — ACT (382/151, home 190/76, shift 192/75, dose split 26/96+49/96, costs 249,940/12,497,000/41,799, native spend 217,772/10,888,600/36,420, legacy48 19/48); act_trace 375 traces rebuilt from RAW48 + SCIENCE029–062 (234 reaches, 83 position-only, per-checkpoint medians 14.8/14.5/12.7/12.7); SmolVLA pilot (12 paired seeds, 1/1 success, controls 22,044, queries 3,682, 250 updates, 126 val forwards, medians 89.5/169.8 mm, stall 262–830, promotion gate promote=false re-derived from csv_rows, checkpoint bytes 1,198,949,927); pi0 (12 episodes 0 k, refusal 8/timeout 4, never-pos 11, min 8.648 mm, 7,188/1,206/5,000, per-checkpoint 0/12 evals with step-4000 NOT_RUN, bytes 2,439,062,161); all 15 retained models + Wilson bounds; every tables/*.tex cell including all 61 numbers.tex macros.

## Remaining work / next bounded action

Queue per R0 (stop-and-wait lifted 2026-11-19, continuous advancement authorized):
1. ~~pkg6: consolidated AUDIT_INDEX~~ — delivered.
2. ~~pkg7: papers-group claims sweep~~ — delivered (provenance digests + all encoder-reuse tables + reproduced_* consistency).
3. ~~pkg8: final coverage summary~~ — AUDIT_INDEX updated; lane coverage exhausted (see index remaining-scope list).
4. ~~pkg9: consume vendored act_055-062 evidence~~ — delivered (4,304 checks PASS). Receipt-level coverage now 345/384 ledger rows.
5. ~~pkg10: consume NPZ.tar.gz + FORMAL_TERMINAL/BOOTSTRAP/MODEL_LOAD_EVENTS content audit~~ — delivered (1,949 checks PASS, 0 failures, 3 flags). npz gap closed; FORMAL_TERMINAL member-verified; loaded-model sets bound to episode models. Lane totals: 8 packages, 6,803 checks, 0 failures, 1 cosmetic finding, 37 cumulative flags. Remaining gaps (all clone-limited): 39 no-revision rows, 48 Windows-path COMMIT.json sources, SMOL_RUN internals, pi0 CHECKPOINT_INDEX, table_loading ms timings, dev/diffusion internals, ROOT_COLLECTION, RECOVERY351 docs.
6. ~~pkg11: portable verify_manuscript + RECOVERY_NPZ + extras bundle~~ — delivered (238 checks, 0 failures, 2 flags). `verify_manuscript_portable.py`: staged tree + derived.json/Path indirection → the byte-identical verifier runs **VERDICT PASS, 214/214, rc 0**; all 134 Windows-path provenance receipts + 48 historical-counter sources resolve with zero content mismatches. `audit_recovery_npz.py`: 24/24 PASS — all 480 RECOVERY_NPZ members byte+sha-bound to EXTERNAL_INPUTS recovery pins and temporal_events rows; extras bundle (pi0 CHECKPOINT_INDEX, smol054 internals, recovery351 docs) inventoried. Lane totals: 9 packages + verifier run, 7,041 checks, 0 failures, 1 cosmetic finding, 39 cumulative flags.
7. ~~pkg12: cumulative flag sweep~~ — delivered (86 checks, 0 failures). Flag disposition: 19/39 entries resolved; 7 clone-limited flags remain (see AUDIT_PKG12.md). Lane totals: 10 packages + verifier run, 7,127 checks, 0 failures, 1 cosmetic finding.

## Deliverables this package (pkg11)

- `verify_manuscript_portable.py` + `verify_manuscript_portable.json` — runs the real `verify_manuscript.py` (byte-identical staged copy) end-to-end: 214 PASS, 0 FAIL, VERDICT PASS. Method: extracted `paper20261105_provenance` bundle farmed into a staged tree (bundle first, clone fills), `derived.json` path strings rewritten to staged locations, `pathlib.Path` subclass translating Windows-literal args via `MANIFEST_MAP` — no assertion weakened. Substitutions verified: ACT_CONTRACT sha `f912f77e…` == ACCEPTANCE031 raw_files record; PI0_INDEX step-5000 bytes == recorded claim.
- `audit_recovery_npz.py` + `audit_recovery_npz.json` — 24/24 PASS, 2 flags.
- `AUDIT_PKG11.md` — full method + results.
- `AUDIT_INDEX.md` + `audit_index.json` — pkg11 rows; remaining-scope list updated.

S1, later ACT comparison and L1 claims remain distinct; source drafts preserved unchanged. Experimental cost this package: none (offline arithmetic only).
