# V3 anchor startup prerequisite

V3 preserves the exact V2 native byte format, anchor source, disk assumptions and all scientific fields/caps. The original preparations and snapshots remain immutable. Current preparation: CONTRACT_PREPARED_V3.json and source_snapshot_v3. Execution remains disabled until a real C005 package binds CONTRACT_FROZEN_V3.json after review disposition.

The serialized controller now creates and force-verifies the single contract-bound anchor before writing MANIFEST.json or dispatching a worker. On resume it verifies the existing anchor before consuming pause markers. The worker independently verifies the already-published anchor before creating its scientific ledger or entering a stage. codec.pack no longer creates anchors lazily.

If the actual first launch froze C005 but anchor NPZ/receipt publication failed, the frozen contract is retained and no scientific MANIFEST, ledger, pending physical action or worker dispatch exists. Repair the storage prerequisite without changing code/inputs, then use the same launch entry without -Decision:

```powershell
& operations/multiroot_correction/entry.ps1 -Action launch
```

Do not delete a contract/lock or use resume to create the first MANIFEST. A valid orphan anchor NPZ can be verified and its missing receipt completed from the same bound source; different/corrupt content is refused. If a live owner or actual run already exists, the existing exact-run controls and no-replay rules apply instead.

C004R_Finding_RESPONSE.md describes F2's scope. Normal STOP/disk-safety boundaries complete the current synchronized RGB unit and checkpoint before returning a recoverable pause. An arbitrary hard interruption before the RGB unit receipt remains UNKNOWN_WORK with charged reservations and no replay; a raw successful case row is insufficient for data admission. After the RGB receipt and advanced checkpoint exist, interrupted parent accounting reconciles once and resumes from the next control. No general cross-file transaction or arbitrary-instruction zero-loss claim is introduced.

All C004R fault tests use isolated CPU/fake worlds and mocked dispatch. Actual GPU/native/camera/Windows detached scientific lifecycle qualification remains NOT_RUN. First finite scientific execution and larger data budgets still require their actual bounded packages, not this README.
