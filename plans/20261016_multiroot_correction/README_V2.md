# V2 lossless native storage preparation

The original CONTRACT_PREPARED.json and source_snapshot remain immutable. The current preparation is CONTRACT_PREPARED_V2.json with source_snapshot_v2. Neither preparation is an executed scientific experiment. A later actual C005 package must bind a separate CONTRACT_FROZEN_V2.json before launch.

All scientific fields, roots, models, thresholds, phase/counter budgets, observations and label semantics match the original preparation. The revision adds only native END storage, disk protection and version binding. Read the final comparison and validation in reports/l1_coordination_20261016/C004_PREPARATION.md.

Each run stores exactly one complete native anchor in native_anchor/<native-SHA>.npz plus its receipt. Its source is the explicit checksum-bound retention870 native bytes. Every H6 END uses a direct, variable-length XOR delta followed by zlib; there are no delta chains or automatic anchor rotation. Packets retain the original byte length/SHA and an encoded delta SHA. Reconstruction verifies the anchor, codec, length, compression stream and original native SHA before supplying identical arrays to the unchanged native restore interface. All RGB, wrapper/model/RNG state, actions and physical traces remain present.

The full anchor is verified and atomically committed before any referring packet is published. Repeated writes accept identical contents; different contents, missing/corrupt anchors, invalid paths/versions/hashes, truncated streams and oversized metadata are refused. The decoder accepts at most64MiB of native payload as a defensive format limit, not a compression promise. Large legal deltas are retained intact. Raw lengths above that explicit format limit are technical errors, never silently truncated.

Run copies and backups must include native_anchor together with all unit receipts/NPZ and checkpoints, preserving directory layout. A delta alone is not an independently decodable checkpoint. No anchor garbage collection is implemented. The in-process anchor cache is keyed by exact run-local identity and file metadata; process restart and forced saved audit verify disk checksums again. Preserved-timestamp tampering is outside the cache guarantee; use the forced audit before a final claim.

Whole-run capacity planning counts uncompressed query/END RGB, a128KiB planned delta and8MiB planned complete-native/checkpoint payload, all expert fragments/chunks/checkpoint slots, trials, merged traces, metadata and atomic-write margin. These are stated assumptions rather than future bounds. The runtime checks free space before new actions, forwards, trials and optimizer updates. It reserves256MiB for a complete safe unit and its checkpoint/atomic writes, plus a512MiB residual floor. A disk-safety pause preserves committed work and is distinct from a policy failure. It does not set or consume a user STOP.

The first launch checks the whole planning estimate; exact resume checks remaining operational headroom instead of requiring space for a second full matrix. Repeated manual pauses or larger future deltas/checkpoints can consume more than planned; the run may stop before completing the matrix. Concurrent external disk consumption can also defeat a prior free-space observation. No storage reservation or full-matrix completion guarantee is claimed.

The user-facing BATs and operations entry remain the same. Use check or read-only monitor now. Only after receiving the actual C005 package:

```powershell
& operations/multiroot_correction/entry.ps1 -Action launch -Decision <actual-C005-path>
```

All real GPU, new-state native parity, camera and live pause/resume qualification remain NOT_RUN. The original C003 was blocked before launch and is never reused or edited to enable V2.
