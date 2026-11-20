# AUDIT_PKG11 — portable verify_manuscript + RECOVERY_NPZ + extras bundle

Lane: `act` · Branch: `codex/devin-act` · Session: `devin-4e5e14f5aefe41fe92528a8b0de2a861`
(https://app.devin.ai/sessions/4e5e14f5aefe41fe92528a8b0de2a861)

Two scripts, stdlib-only, offline, `exit 0 = PASS`, each writing a sibling `.json`.

## 1. `verify_manuscript_portable.py` — runs the REAL verifier end-to-end

Result: **VERDICT PASS — 214/214 checks, 0 FAIL lines, rc 0**
(`verify_manuscript_portable.json`; staged `verify_manuscript.py` verified
byte-identical to the clone's `papers/20261105_strong_model_comparison/verify_manuscript.py`).

This closes the pre-existing gap where the verifier could not run in the
portable clone because `derived.json` provenance names 134 absolute Windows
receipt paths (128 `C:\`, 6 `E:\`). All 134 receipts are now vendored in
`devin/evidence/paper20261105_provenance/EVIDENCE.tar.xz`
(19,656,512 B, sha256 `7225e58c…e4fb` == INVENTORY; verified in-script).

### Exactly what the script does (staged-tree method)

Builds a throwaway tree `S` under `tempfile.mkdtemp` so that every recorded
location == the discovered location, then executes the untouched verifier:

1. **Extract** the provenance bundle (sha-verified against INVENTORY first).
2. **Symlink-farm** every bundle member into `S` at its tar relpath
   (128 `reports/…`, 28 `smol/…`, 1 `deliverables/…`, 1 `plans/…` links),
   then farm the clone's same-named top dirs (`reports`, plus any shared
   tops) to fill gaps — bundle members take precedence, clone fills 2,134
   remaining files.
3. **Copy** the whole `papers/20261105_strong_model_comparison/` dir
   byte-identical into `S` (code, docs, `tables/`; only pdf/png skipped).
4. **Substitutions** (each verified against an independent record, none
   weakening an assertion):
   - `ACT_CONTRACT` (`E:/…/act_cli_formal001_18fd19c1…/formal_work/evaluation/CONTRACT.json`):
     extracted from the reassembled `act_cli` blob; sha256 `f912f77e…ce60`
     == `ACCEPTANCE031.raw_files` record for that exact member — the same
     file the manuscript's `contract_sha256` `eb8a581f…` binds canonically.
   - `PI0_INDEX` (`reports/pi0_modelscope_amd_20261028/window5_closeout/CHECKPOINT_INDEX.json`):
     extras-bundle `science_run/CHECKPOINT_INDEX.json`; step-5000 bytes
     `2,439,062,161` == the recorded identity claim before staging.
5. **derived.json path indirection** — rewritten in the staged copy only:
   each `provenance[*]['path']` (a Windows absolute) → `os.path.join(S,
   member)` via `MANIFEST_MAP.json` (128 entries), or the clone-tail
   `doastraforgpt\…` relpath for the unmapped entries; `smol.run_root` →
   `S/smol/runs/cloud`. No digests or values change — only where the file
   is looked up. `ACT_RESULTS.csv` stays pristine (its provenance digest
   still binds the real artifact bytes).
6. **Path monkeypatch** (the sanctioned indirection): the subprocess runs
   `_portable_runner.py`, which replaces `pathlib.Path` with a subclass
   *before* `make_tables` is imported. Any `Path('C:\\…')`/`Path('E:\\…')`
   argument — the 48 CSV `source` strings, acceptance literals — is
   translated through `MANIFEST_MAP` to the staged member (clone-tail
   fallback). Non-Windows arguments pass through. Every assertion
   (`is_relative_to(ROOT)`, digest equality, path-string equality, per-row
   receipt content) runs unmodified against real member bytes.

### Outcome details

- All 134 provenance receipts resolve and pass their recorded
  `path`/`sha256` bindings; **zero receipt content mismatches**.
- The 48 `ACT historical counter` sources — previously clone-absent —
  resolve through the map and their embedded `row` payloads re-verify.
- `validate_act_final` runs fully: contract unit order, summary partition,
  native_costs {249,940 / 12,497,000 / 41,799}, CSV row order, all macros.

## 2. `audit_recovery_npz.py` — RECOVERY_NPZ bundle + extras inventory

Result: **24/24 PASS, 0 failures, 2 NOT_RECOMPUTABLE**
(`audit_recovery_npz.json`).

- `RECOVERY_NPZ.tar.gz`: 50,133,419 B, sha256 `d1102e11…cd3ef` == INVENTORY
  == Drive index (`doastra_recovery_npz_480_d1102e116259d4e9`).
- 480 members `runs/{ensemble_split_20261010,pool_confirmation_20261011}/model_{6101,6102}/units/diagnostic/<sha>.npz`
  — every member verified **byte + sha256** against its `EXTERNAL_INPUTS`
  `group=="recovery"` pin (all 480 pins, `LOCAL_ORIGINAL_NOT_IN_CLONE`).
- Bound to `temporal_events.csv`: all 480 F3+Step4 rows carry receipt
  `<stem>.json` paths in the same dirs; F3↔ensemble_split, Step4↔pool_confirmation,
  12 arm cells × 40 rows, model dirs consistent.
- `paper20261105_extras/EVIDENCE.tar.xz` (318,216 B, sha `4a9daf51…f16e0` ==
  INVENTORY): 443 file members inventoried — `three_lines_completion_20261104/{pi0,root,smol}`,
  `recovery351*` docs; pi0 `CHECKPOINT_INDEX` (8 checkpoints COMMITTED,
  tier `PROVIDER_API_FULL_BYTE_SHA256_READBACK`, step-5000 bytes match);
  every extras∩clone overlap byte-identical.
- 2 flags: npz array-level statistics (per-pixel payload content beyond
  digests) and recovery351 doc semantics (inventoried, not re-derived).

## Lane totals (post-pkg11)

9 audit packages + verifier run · **7,041 numeric checks** + ledger table ·
**0 failures · 1 cosmetic finding · 39 cumulative flags**
(6,803 + 214 + 24; flags 37 + 2).
