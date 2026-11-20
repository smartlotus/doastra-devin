# C01 launch request — C-NOMINAL-SUPPORT-V1

Status: **READY_FOR_AUTHORIZATION** — this document requests; it does not authorize.
Date: 2026-09-30 · Parent: the L1 model master plan §8.2 · Admission: L1-C00 (COMPATIBLE).

## The experiment

Two arms, two new optimizer seeds, one frozen 10,000-update recipe, one full-task home
endpoint:

| Arm | Training support | Students |
|---|---|---|
| SMALL13 | the original 13 m1-train demonstrations (D1's own pool) | seeds 883101, 883201 |
| MERGED77 | 13 + 64 cohort_a demonstrations (dedup verified, five-fold) | seeds 883101, 883201 |

Evaluation: 50 fresh home resets per model (window 890000–890199, disjoint assignment),
200 episodes total, registered full-task predicate including lift, 18 mm placement,
release, 45 mm withdrawal and the 5-row settle.

## Cost prediction (from D1 receipts, not extrapolated across tasks)

| Item | Basis | Hours |
|---|---|---|
| 4 × 10,000-update training | D1 receipt 446.8 s per candidate (12 candidates, 5,361.3 s) | 0.497 |
| 200 home episodes | D1 receipt 3.02 s per episode (20 episodes, 60.3 s) | 0.168 |
| Merged-bundle construction | CPU prep, recorded separately | (small) |
| Reference total | | **≈ 0.665** |
| Stress 2–4× (new data path, first merged build) | | 1.3–2.7 |
| Requested cap | | **2.0 active hours** |

This is a measured-basis prediction inside the same lab entry points D1 used — not a
cross-task extrapolation. The lab's own progress ledgers bill every unit; missing records
are UNKNOWN, never zero.

## What the authorization buys

The answer to the CubePlace question the plan §8.2 poses: **can a sufficiently large pool
of qualified full-task demonstration trajectories produce a usable student** — a qualified
full-task baseline before any spatial model work on this task. Two
preregistered outcomes only: the support route qualifies for a small spatial pilot design,
or it closes at this version with a complete negative result.

## Conditions already bound (no UNBOUND fields)

Seeds/reset window (structured scan clear), 77-ID merged list with five-fold dedup proof,
train-only statistics rule, merged-bundle construction properties with pre-training
validation, recipe/checkpoint rule, endpoint, gate, verdicts, cost cap and counting rule,
exposure declarations. See `C01_PROTOCOL.json`, `ANALYSIS_SPEC.md`, `SOURCE_MANIFEST.json`.

## Standing exclusions

No third pool, no D1 resume, no probe re-runs, no relabelled blind material, no early-loss
seed screening, no phase sampling, no spatial scan in this experiment, and no automatic
start: the lab's existing run control executes only after an explicit user instruction
naming `C-NOMINAL-SUPPORT-V1`.
