# AUDIT_RECEIPTS — offline audit of the vendored ACT runtime archives (lane `act`)

Lane: `act` · Branch: `codex/devin-act` · Session: `devin-4e5e14f5aefe41fe92528a8b0de2a861`

R0 vendored the eight Drive archives `act_055–062` (full-byte sha256 PASS vs
DRIVE_INDEX) as `devin/evidence/act_runtime/act_cli/EVIDENCE.tar.xz.part-*`
plus `act_059`'s `ACT_HISTORY.tar.gz.bin`. This package consumes them against
the lane's remaining NOT_RECOMPUTABLE surface: episode receipts, per-file
commit digests, trajectory-derived aggregates, and the worker/scope history
pack.

```
python3 -B devin/work/act/audit_receipts_claims.py   # writes audit_receipts_claims.json
```

## Result

**4,304 checks · 0 failures · 10 NOT_RECOMPUTABLE / provenance flags.**

## Reproduced

### Reassembly + vendoring fidelity
- 9×50 MB parts → EVIDENCE.tar.xz: bytes and sha256 match
  `INVENTORY.split_blobs` (`93c56472…766`).
- 8 archives map 1:1 to `ACCEPTANCE055`–`ACCEPTANCE062` via `raw_files` path
  prefixes (`act_cli_formal001_<notebook-uuid>`); every non-npz `raw_files`
  entry matches recorded bytes+sha256. Missing entries are exactly the
  per-episode `INITIAL_PIXELS.npz`/`PIXELS.npz` (244 total: 30 archive npz +
  npz referenced inside commit manifests — digests recorded, bytes excluded
  by design → PROVENANCE).
- `FORMAL_SCOPE.json`/`NATIVE_TERMINAL.json` sha256 == acceptance
  `scope`/`native_terminal` records.

### Per-episode receipts (122 episodes, revisions 55–62)
- `NATIVE_COMMIT.json` internal chain: `unit`/`outcome`/`row` match
  RESULT.json; `contract_sha256` == acceptance `contract_sha256`; every
  `files` digest verified against the actual vendored bytes.
- `RESULT_NATIVE.sha256` == sha256(RESULT.json) — provider-result binding.
- Ledger equality: outcome, success, controls, physics_steps
  (`physics_returned`), neural_queries (`query_returned`) — all 122 rows.
- TRAJECTORY: `states = actions+1 = trace+1 = steps+1`;
  `truncated == (steps==1000)`; counters identical to RESULT.
- **Trajectory → SCIENCE re-derivation decoded and reproduced for all 122:**
  `min_dxy_mm = min(dxy)·1000`, `final_dxy_mm`, `yaw_at_min_dxy_deg` and
  `final_yaw_deg` (|deg(block_yaw)|), `position_ever = min_dxy ≤ 15 mm`,
  `orientation_ever = min |yaw| ≤ 5°`,
  `first_joint_hit` = first index where dxy ≤ 15 mm AND |yaw| ≤ 5° hold
  **sustained through horizon**, and `success ⟺ first_joint_hit ≠ None` with
  `steps == first_joint_hit` for successes (early stop).
- `BATCH_TIMING.selected` == episode id set per archive.

### ACT_HISTORY pack (inside act_059)
- Gzip `ACT_NATIVE_HISTORY_PACK_V1`: manifest `[{bytes,path,sha256}]` +
  concatenated payloads. 120 entries = history/029–058 ×
  {acceptance, scope, worker, terminal.tar.bin}; all payload digests verify.
- 30 `acceptance.json` payloads are byte-identical to vendored
  ACCEPTANCE029–058.
- `scope.json`: qualification cursor `qualification_queries_before ==
  52 + 4·(n−29)`, cap 4, all 30.
- `worker.json`: uniform `PAUSED_AT_EPISODE_BOUNDARY`, denominator 384,
  `statistics_withheld` records the two unresolved inherited UNKNOWNs;
  `summary.contract_sha256` equals the uniform NC contract digest;
  `inherited_native_commits` chains as running sum of prior
  `native_local_commits`; local commits ⊆ scope `eligible`; union of units =
  **287 ledger rows** with `native_revision` == first-seen batch for every
  revised row; the 11 covered units whose ledger `native_revision` is empty
  are exactly batch-29 (re-)commits.

## Still absent / provenance

- 48 historical counters + series digest: `C:\Users\…COMMIT.json` sources
  remain unvendored (coverage now bounded: 345 of 384 ledger rows have
  receipt-level evidence; the 39 uncovered are the no-revision rows minus
  the 11 batch-29 re-commits).
- SMOL_RUN internals, pi0 CHECKPOINT_INDEX, table_loading timings,
  dev_fresh/shared_cut, diffusion curve internals — not in this evidence.
- npz payloads (digests recorded), RECOVERY351 referenced docs,
  ROOT_COLLECTION locator, FORMAL_TERMINAL.tar / BOOTSTRAP.log /
  EVENTS.jsonl member-level content (digests verified).
