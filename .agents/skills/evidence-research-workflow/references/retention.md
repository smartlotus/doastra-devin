# Stage storage and lossless preservation

A summary table cannot reconstruct a model, optimizer, trajectory, image, replay or UNKNOWN event. Quantization, FP16 conversion, stripping optimizer/RNG, removing failed seeds or rewriting denominators never count as lossless reduction.

| Artifact | Default | Reclamation evidence |
|---|---|---|
| Final/deployed model, exact resume point, configuration/split/seed identity | Hot and pinned | Preserve downstream dependencies and registered recovery |
| Raw data, trajectories, failed/UNKNOWN evidence, source hashes, budgets, reviews, papers | Preserve | Cold-storage design needs byte retrieval and intact source references |
| Identical initialization/checkpoint copies in COMPLETE immutable stages | Same-filesystem hardlink | Full SHA/length match, no producer/future writer, original paths retained, aliases read-only |
| Unique prior checkpoint generation not read downstream | Lossless cold archive | Full decode SHA/length, original metadata and archive hash indexed before unlink; restore before reading |
| Registered disposable cache | Exact-file removal | Explicit recipe and unchanged inputs, producer closed, no consumer pin |
| Live/paused recovery input, other owner's work, unclassified item | Pin/defer | Age or missing process name alone proves nothing |

Hardlinks preserve bytes and paths, not independent write behavior, file IDs or per-alias timestamps. Only immutable files qualify. Mark aliases read-only and materialize an independent new file before writing. Inventory original mode and modification time. Hardlinks do not provide a second disaster-recovery copy. Logical savings differ from device free change during concurrent work. See [Microsoft's hardlink semantics](https://learn.microsoft.com/en-us/windows/win32/fileio/hard-links-and-junctions).

Cold archives retain all original checkpoint bytes, including optimizer/RNG. Keep final models hot and pin every downstream source/asset. Reserve worst-case temporary output plus existing free/output caps. Process one file at a time with small buffers and low CPU priority. Check STOP/time/free floor between chunks. No useful compression gain means keep the original. Persist verified archive identity before unlinking an exact source.

## Library contract

`scripts/storage.py` exposes `validate`, `apply`, `restore`, using the standard library. Plans require explicit project-relative files, positive allowlists, protected prefixes, immutable closure proofs, hashes, finite time and free floors. Symlinks/junctions/escapes are refused. The library does not classify candidates, inspect every consumer or grant permission: a project adapter does that.

Each job has one storage writer and an exact-file journal: PREPARED → verified destination → committed action. No recursive deletion or uncertain automatic replay. Commit/fsync FILES.csv before RESULT, which binds inventory/journal hashes; ERROR overrides a standalone terminal result. Interrupted hardlink replacement is explicitly reconciled by checking both hashes, shared file identity and read-only state, never by replaying replacement. Gzip recovery can use the verified pre-unlink journal record. Do not remove a lock merely by age.

Cache removal is disabled by default in the generic helper. A project adapter must positively accept each exact file and its verified regeneration contract through `cache_admission`; filename suffix exclusions are only secondary protection. Generic authorization provenance accepts the destination's own label, while the doastraforgpt adapter separately binds its actual user instruction.

Restore to a new absent project path, including the original path after a cold archive if still absent. Verify archive, decoded size and original SHA before atomic commit. Never overwrite a live input. Restoration needs enough space for the uncompressed file; record it and update the dependency index before consumer use.

## Automatic boundary

Commit next-stage dispatch first. A separate bounded maintenance request waits for real qualification, verifies producer completion/audit and executes on CPU. It never writes research BUDGET/RESULT or controls experiments. STOP, failed qualification, source drift or insufficient space defer it; failure must not look like a failed research launch or cause duplicate dispatch.

The sample adapter admits closed historical initialization dedup and P2 prior-generation archiving after eight audited endpoints and next-stage native qualification. It verifies contract/protocol digests, exact endpoints, root/home, six-control counters, saved row and array hashes. It pins final endpoints and old failed/UNKNOWN parents. No original contract hash or run budget is rewritten. Both checkpoint generations remain byte-recoverable; cold paths must be restored before reading.

The current frozen P2 evaluator has no separate maintenance reservation. Its remaining output growth cannot safely be bounded independently of its shared cap, so unique-checkpoint gzip is **automatically deferred without mutation while evaluation is active**. Revisit the zero-mutation deferral at clean evaluation closure using its final bound completion receipt; reserve simultaneous original/archive storage before each file. Future contracts should reserve maintenance coexistence plus the next worker's scratch/output growth before freeze. Do not move temporary archives outside counted roots to evade an experiment cap. Zero-additional-copy dedup and separately admitted caches can proceed when eligible.

The existing evaluation wrapper provides the post-closure trigger: after its scientific child actually exits with code zero, it calls the existing completion verifier and invokes the one-shot stage-handover CLI once, bounded to 660 seconds. It validates the resulting maintenance inventory/journal, preserves the research exit code, and never replays an existing request or partial operation. This is an event in the current wrapper, not a new watcher/daemon. The trigger is fixture-tested; the actual future P2 completion event must be reported separately.

## Migration truth

Bind paths and proofs anew; a copied authority label is not permission elsewhere. Copy-based exports may recreate hardlink duplicates, so retain the manifest. Same-disk archives/dedup do not protect against disk failure. Remote model/data backup needs an authorized destination plus integrity/recovery evidence; a code Git push provides neither.
