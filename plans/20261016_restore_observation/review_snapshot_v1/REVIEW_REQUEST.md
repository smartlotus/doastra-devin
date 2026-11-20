# C006 static review packet v1

Status: CPU-tested implementation; no real backend, renderer, restore or training has run. The module and tests are new files. RUN_ROUTE.diff isolates the only run.ps1 change against the verified private backup parent. Snapshot bytes are immutable; use the MANIFEST hashes, not current HEAD.

Question: Is this minimal implementation faithful to C006/v1, especially actual-before-original-assertion durability, strict mismatch as data, forbidden hidden calls, two-backend conditional sequence, cumulative accounting and STOP/no replay? Identify concrete correctness issues, not optional redesigns. The original production native.restore is untouched.

Read first: task contract, research/restore_observation.py, tests/test_restore_observation.py, FACTORY_PREFLIGHT_PREPARED.json (exact upstream constructor/getter/close direct call context), CPU test XML. Open only relevant callers in this snapshot to resolve findings. Expected raw historical joints before float32 are unknown. Raw NPZ stay local. Model state construction is allowed; neural model construction/loading and physical stepping are forbidden. No claim of arbitrary-crash transactional recovery: incomplete evidence is UNKNOWN and is refused, never rerendered automatically. A safe pause after B was released may not resume the reused-B case; it must retain partial STOPPED and report.

Return a concise ACCEPT/REVISE with path/symbol, trigger, evidence and minimal correction. No execution or new experiment proposals are needed for this code review.
