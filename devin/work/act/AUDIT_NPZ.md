# ACT lane — pkg10: NPZ payloads + terminal/meta content audit

Session: devin-4e5e14f5aefe41fe92528a8b0de2a861
Script: `devin/work/act/audit_npz_terminal.py` (stdlib only)
Result: `devin/work/act/audit_npz_terminal.json`
**1,949 checks — 0 failures — 3 recorded NOT_RECOMPUTABLE**

Consumes R0's newly vendored `devin/evidence/act_runtime/act_cli/NPZ.tar.gz`
(244 files) on top of the pkg9 evidence tree, and does content-level audit of
the per-archive terminal/meta artifacts previously only digest-verified.

## Reproduced

**Bundle provenance**
- `NPZ.tar.gz` byte count + sha256 == `INVENTORY.files` record
  (`a7494a0d…5f`); extracts to 244 episode `.npz` (122 × PIXELS +
  INITIAL_PIXELS) overlaying the EVIDENCE tree.

**Per-episode npz (122 episodes × 8 checks)**
- Each npz file sha256 == `NATIVE_COMMIT.files` digest **and** == the
  acceptance `raw_files` digest (double binding).
- INITIAL_PIXELS.npz members = {cam_top, cam_side}; PIXELS.npz members =
  {initial,final}_cam_{top,side}; `PIXELS.initial_*` payloads byte-identical
  to INITIAL_PIXELS members.
- Every `.npy` header: `|u1`, shape (224,224,3), C-order.
- `RESULT.initial_pixels_sha256` decoded: sha256 of the concatenated raw
  `.npy` payloads — reproduced for all 122.
- `RESULT.initial_sha256` decoded: sha256 of the canonical
  `json.dumps(INITIAL.json, sort_keys=True)` — reproduced for all 122.
- OPEN.json: unit == episode id, contract_sha256 == archive acceptance
  contract, status OPEN; OPEN_NATIVE.sha256 == sha256(OPEN.json bytes).

**Per-archive meta (8 archives)**
- BOOTSTRAP.log present, uniformly 0 bytes (aggregate check).
- ENTRY_EXIT: notebook_uuid == archive uuid, `formal_terminal_written` true,
  `error_type` null. ADMISSION: uuid match, scope `{automatic_replay: false,
  max_formal_episodes: 16, optimizer_updates: 0}`. LIFECYCLE main_returncode
  0. CLI_RESTORE native_calls 0 at boot.
- MODEL_LOAD_EVENTS.jsonl: `model_load_entered` == `strict_model_load_returned`
  per archive; loaded `(model_id, checkpoint_sha256)` set == the set of
  models across that archive's episodes; terminal `counts` self-consistent.

**FORMAL_TERMINAL.tar**
- `NATIVE_TERMINAL.archive.{sha256,bytes}` == FORMAL_TERMINAL.tar itself for
  all 8 archives — the provider terminal archive binding is now verified
  against file bytes, not just recorded digests.
- All 176 members per archive resolve to on-disk files and are
  byte-identical.
- `history/05N/terminal.tar.bin` payloads in the ACT_HISTORY pack are
  byte-identical to the matching archives' FORMAL_TERMINAL.tar for
  055–058 (the four batches covered by history).

## Still flagged (3)

- BOOTSTRAP.log line-level audit (files are empty; presence recorded).
- EVENTS.jsonl / NEURAL_EVENTS.jsonl per-event semantics — digests already
  verified via NC.files/raw_files; content decode out of scope.
- `qualification/` internals — digests verified; qualification semantics
  out of scope.

## Lane status

The pkg9 "npz payloads" gap is closed: every npz-bound check is now
REPRODUCED. Lane totals become **8 audit packages, 6,803 numeric checks +
ledger table, 0 failures, 1 cosmetic finding, 37 cumulative flags (3 new)**. Remaining
un-audited scope: 48 Windows-path historical COMMIT.json sources, SMOL_RUN
internals, pi0 CHECKPOINT_INDEX, table_loading ms timings, dev/diffusion
internals, ROOT_COLLECTION locator, RECOVERY351 referenced docs.
