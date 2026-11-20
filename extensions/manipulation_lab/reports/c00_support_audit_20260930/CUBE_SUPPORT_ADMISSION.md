# CubePlace support-pool admission — L1-C00

Task L1-C00 · 2026-09-30 · CPU_OFFLINE read-only audit · no training, evaluation, probe
rerun, pool start, or threshold change. Companion files: `COHORT_COMPATIBILITY.json`
(machine-readable checks), `CUBE_EXPOSURE_LEDGER.json` (consolidated exposure).

## Verdict

**COMPATIBLE — a `C-NOMINAL-SUPPORT-V1` (13 vs 13+64 @ 10,000 updates, full-task home
endpoint) experiment would be new, non-duplicate, and executable on current artifacts**,
under the five conditions listed at the end. This audit does not authorize that experiment;
it clears the way to propose its freeze (L1-C01) with a real cost estimate.

## What was checked, with what evidence

| Question | Answer | Evidence |
|---|---|---|
| Same task and environment? | Yes, byte-equal | `task_contract.spec` and `.environment` (7d473590…) identical in `cube_place_cohort_a` and `m1_research_20260925_001`; `image_transform` identical |
| Same input/action contract? | Yes | action (n,4), observation.state (n+1,6), two 128×128×3 cameras, identical file keys; goal XY appended to state at deployment in both (`goal_position_v1` — disclosed given information, not RGB-localized) |
| Recording quality? | 64/64 clean | `STATUS.json`: 64 attempted, 64 success, all lifted, 0 technical failures, one expert identity hash, rendered |
| File integrity? | 256/256 hashes recomputed OK | all 64 episodes × 4 arrays |
| Duplicate of the 13 train episodes? | No, five-fold | zero overlap in source_run+index, episode id, trace hash, per-file sha256, generation seed (830xxx vs 877xxx, different recordings) |
| Has an equivalent experiment already run? | **No** | see table below |
| Historical exposure of cohort_a? | Minor and now ledgered | probe consumed all 64 as evaluation anchors; exactly 1 episode ever fit (6 engineering runs, ≤500 updates); bundle bytes unchanged since 2026-09-24 |

## Equivalence check (plan §8.2: "确认是否已经被某个训练试验使用")

| Prior experiment | Data | Scale | Question | Equivalent to C01? |
|---|---|---|---|---|
| C4 dose (2026-09-25) | **c3_x_offset_20260924_001** (12 episodes, a different rehearsal recording — not cohort_a, not m1) | 4/8/12 episodes, 1,000 updates | demonstration dose response | No |
| Sampler comparison (2026-09-24) | cohort_a, **1 episode** | 500 updates × 4 arms | uniform vs motion-balanced sampler | No |
| Budget microprofiles (2026-09-24) | cohort_a, 1 episode | 20 updates × 2 | engineering timing | No |
| D1 pools (2026-09-28) | m1_research train-13 only (verified in all 12 training manifests) | 10,000 updates | candidate screening | No — and it is exactly the "small-pool arm" a C01 would reuse |

A 13-vs-13+64 merged-pool comparison at the frozen 10,000-update recipe on the full-task
home endpoint has never been executed.

## What a C01 protocol must bind (conditions)

1. Merged ID list (13 m1-train + 64 cohort_a, deduplicated by content hash) with
   train-only normalization statistics recomputed on that exact pool.
2. Explicit declaration that the merged pool consumes cohort_a's own 40/12/12 split
   structure — legitimate only because the probe already consumed all 64 (no blind
   material exists); reference `CUBE_EXPOSURE_LEDGER.json`.
3. Fresh home evaluation resets — not 880300-880303, not the 830xxx generation seeds.
4. Task contract, loaders, success predicate (incl. retreat and 5-row settle) unchanged
   from D1; no phase sampling, no early-loss seed screening.
5. Cost estimated from D1 receipts (10k-update jobs), not from C4's 1k-update runs.

## What this admission does not do

It does not launch, freeze, or schedule anything. If the merged-pool arm fails its
preregistered capability gate, the data-support route closes at that version (plan §8.2);
independence for confirmation still requires newly recorded cohorts regardless of outcome.
