# AUDIT_PKG12 — cumulative flag sweep (39 NOT_RECOMPUTABLE entries)

Lane `act` · `codex/devin-act` · Session `devin-4e5e14f5aefe41fe92528a8b0de2a861`
Script: `audit_flag_sweep.py` (stdlib-only, exit 0 = PASS) → `audit_flag_sweep.json`
**Result: 86 checks, 0 failures, 7 consolidated honest flags.**

Consumes the four vendored evidence bundles to close the cumulative flag list:
`act_cli/EVIDENCE.tar.xz` (act_055–062), `act_cli/NPZ.tar.gz` (244),
`recovery_npz/RECOVERY_NPZ.tar.gz` (480), `paper20261105_provenance` +
`paper20261105_extras` EVIDENCE tarballs.

## What was decoded and verified

### A. EVENTS.jsonl semantics (was: event-level structure undecoded)
- Event kinds: `{environment_construct|reset|control|query}_{entered,returned}`,
  `served_action`, `post_action_state`, `native_reservation`.
- `counts` is a merged event-kind + resource tally (e.g. `physics_returned`
  = 50,000 = 50 physics steps/control × 1,000 controls — ties to the
  physics_steps claim scale).
- `served_action` count == `RESULT.steps` per episode (1,000);
  `entered`/`returned` pairs balanced per episode; `native_reservation`
  `charged` monotone non-decreasing.

### B. Qualification chain (was: internals flagged)
- 8 archives × `QUALIFICATION_BUDGET.cumulative_queries_before` =
  {156,160,164,168,172,176,180,184} — a +4-per-archive chain ending at **188,
  exactly the `ActQualificationQueries` macro** verified in pkg11a.
- `scope_sha256` distinct per archive; `RECOVERY351.scope_sha256 ==
  BUDGET.scope_sha256` per archive; `inheritance_sha256` uniform
  `20f9e5b2…`; `already_spent_queries == 12` everywhere.
- `QUALIFICATION_NATIVE.files` binds each `NEURAL_EVENTS.jsonl` sha to
  `contract_sha256 eb8a581f…`.
- NEURAL_EVENTS per-line: 4 query_entered + 4 query_returned + 4
  served_action per archive; chunk len 16, valid all-true, 64-hex
  observation sha, `inference_s > 0`.

### C. RECOVERY_NPZ array-level re-derivation (was: digests only)
**Strongest pkg12 result:** all ~40 testable `temporal_events` columns are
re-derived **exactly** from the vendored `dxy.npy` / `yaw_error_deg.npy`
arrays on **480/480 episodes** — category (`joint_success` ⟺ joint-satisfied
at horizon ∧ all-satisfied from first joint index), first indices,
ever/terminal/initial bits, satisfied-state counts, longest runs,
entries/exits (raw False→True / True→False transitions), values-at-first-
index, `controls == len − 1`. Success thresholds: `dxy ≤ 15 mm` ∧ `|yaw|
≤ 5°`.
- Member census: `ensemble_split_20261010` → 24 `.npy`/episode × 240;
  `pool_confirmation_20261011` → 12 × 240. All dxy/yaw `<f8` C-order,
  length == `saved_states`.

### D. Episode npz (244, PIXELS/INITIAL_PIXELS)
All parse cleanly; npy header census uniform `('|u1', (224,224,3), False)`
× 732 arrays (3 per file).

### E. SMOL_RUN internals + provenance rows (was: 6 rows flagged)
- `runs/cloud` members resolved via `MANIFEST_MAP`; PROMOTION_250
  `{promote:false, paired_valid:12, legal_rate:1.0, net_success_gain:0}`;
  evaluation/0 and /250 = 12 episode JSONs each, 1/12 success each;
  the lone step-250 success is the 20-control early-stop episode
  (seed 18103003, final_distance_m 0.0105); VALIDATION_0+250 rows 63+63
  = 126 == claim; `BUDGET.phase == 'closed250'`.
- All 6 SMOL_RUN provenance rows resolved: 4 file digests verify exactly
  against `derived.json` (PROMOTION/BUDGET/VALIDATION_0/VALIDATION_250);
  2 evaluation-directory rows — members resolve (12 files each) but the
  recorded directory-digest composition is not evident (member files
  individually verified instead — informational, not failed).
- `ACCEPTANCE054.json` + `ANALYSIS.json` shas verify against
  `derived.json` provenance (closes the pkg5 acceptance_proof flag).

### F. recovery351 docs (was: inventoried only)
295 files under `extras/recovery351/`; 223 JSONs parse (65 distinct key
shapes); scope semantics verified via the per-archive `RECOVERY351.json`
binding in section B.

### G. dev/diffusion internals, ROOT_COLLECTION (clone-side inventory)
`numerical/` dev_*.json + diffusion CSV/summary/provenance inventoried
(keys/rows/cols info'd) — the extras bundle does **not** vendor dev/
diffusion/root_collection/correction_mae/table_loading inputs; these stay
flagged below.

### H. Ledger no-revision rows (documented, not unverifiable)
50 no-native-revision rows total; 11 covered by batch-29 re-commits
(pkg9); the other **39 never-executed rows have no receipt by
construction** — registered but unexecuted, so no evidence can exist.
Documented precisely; no flag needed.

## Flag disposition (39 cumulative entries → 7 remaining)

**Resolved: 19 recorded flag entries** — EVENTS/NEURAL semantics,
qualification internals, BOOTSTRAP/EVENTS line-level, FORMAL_TERMINAL
contents, npz payloads, RECOVERY_NPZ arrays, RECOVERY351 docs ×2, SMOL_RUN
internals + 6 provenance rows + ACCEPTANCE054 proof sha, 48-counter
sources + series digest, identity.act_bytes source, pi0
CHECKPOINT_INDEX ×2, verify_manuscript provenance pass.

**Remaining: 7 consolidated honest flags** (each evidence-absent /
clone-limited, one-line reason in `audit_flag_sweep.py`):
1. `table_loading.tex` ms timings — not recorded in any vendored artifact.
2. Bootstrap CI draws — numpy redraws not serialized.
3. Figure pixel content — rendered pixels not vendored.
4. Manuscript prose numbers beyond derived.json/tables — no machine
   source.
5. PyMuPDF nine-page visual check — rendering engine not vendored.
6. npz ambiguous-semantic columns (`*_new_entry_after_t0`,
   `minimum_threshold_gap_controls`, yaw_after_first_position,
   position_after_first_yaw) — partially decoded, semantics not evident.
7. Development-pool internals: 25-manifest registration audit,
   dev_fresh/shared_cut/reduction internals, correction_mae npz,
   ROOT_COLLECTION locator — inputs not vendored in any bundle.

## Reproduce
```
P=$(uv python find 3.11)
$P -B devin/work/act/audit_flag_sweep.py   # -> audit_flag_sweep.json, rc 0
```
