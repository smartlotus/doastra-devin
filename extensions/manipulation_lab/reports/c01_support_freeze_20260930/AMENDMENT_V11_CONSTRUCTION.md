# C01 amendment V1.1 — merged-arm construction adapted to the lab dataset contract

Recorded 2026-09-30, before any C01 launch. V1 was never launched, so this is a
pre-launch binding correction, not a result-driven change (plan §11.5).

- What changed: `MERGED77`'s construction. The standard `build_dataset` hard-codes a
  1/5+1/5 held-out split and `verify_dataset` requires non-empty validation/test
  partitions, so "train partition == 77" was unbuildable. The arm now trains on the
  **directly assembled** dataset `datasets/c01_support_merged_20260930` (77 episodes:
  75 train + 1 validation + 1 test; the last 2 sorted cohort_a ids held out for the
  trainer's internal validation metric only, never checkpoint selection). All arrays are
  hard-linked byte-identical, hash-verified, and the bundle passes the lab's own
  `verify_dataset` including source re-verification. Small arm unchanged: the existing
  `m1_research_20260925_001` bundle (train 13, its own train-only statistics).
- What did NOT change: gate, endpoint, seeds 883101/883201, reset window 890000-890199,
  10,000-update recipe, cost basis, exposure declarations.
