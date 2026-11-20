# Pairing increment — execution status (2026-09-27)

**Executed once, CPU-only.** No expert generation, policy loading, inference, simulation, training or
GPU work. Historical data and unrelated Agent changes were preserved; nothing under the N9 run or its
final package was modified.

## Verdict

`NO_MATERIAL_AGGREGATE_INTERVENTION` — a full-sample distance is below the investment screen.

| Quantity | Value | Unit |
|---|---:|---|
| Q* (correctly paired CW aggregate) | 4, 4, 3, 5 | planned expert-generation attempts |
| Q_raw (matched raw Wilson aggregate) | 4, 4, 4, 4 | planned expert-generation attempts |
| d_raw = D(Q*, Q_raw) | 1 | attempts reassigned |
| d_pairing = median of 1,000 D(Q*, Q_shuffled) | 1.0 | attempts reassigned |
| Deletion screens passed | 2 / 10 | (both thresholds ≥ 2 required in 8) |
| Unsupported deletions | none | all ten retained h ≥ 5 for both teachers |
| Analysis runtime | 12.2 s active | cap was 3,600 s |

The full-sample screen requires both distances ≥ 2; `d_raw = 1` and `d_pairing = 1.0` fail it, so the
verdict was decided at that gate and the deletion screen is reported for completeness.

## Artifacts

`reports/l1_pairing_increment/<binding_digest>/` (digest recorded in `RUN_SUMMARY.json` beside it):
`BINDING_MANIFEST.json`, `BINDING_VALIDATION.json`, `INPUT_AUDIT.json`, `NORMALIZED_OUTCOMES.json`,
`SHUFFLE_BANK.npy`, `SHUFFLE_BANK_HASH.json`, `TEACHER_SCORES.csv`, `AGGREGATE_ALLOCATIONS.csv`,
`SHUFFLE_ALLOCATIONS.csv`, `LEAVE_ONE_GROUP_OUT.csv`, `DECISION.json`,
`PAIRING_INCREMENT_DECISION.md`, `TEST_EVIDENCE.md`, `SOURCE_HASHES.json`, `OUTPUT_HASHES.json`.
Runner: `research/generalization/pairing_increment.py`, CLI `pairing-increment`, tests
`tests/test_pairing_increment.py` (39 cases; 47 existing research tests rerun green).

## Boundaries

- Quotas are planned expert-generation attempts in `proposed_only` status. No accepted-trajectory,
  yield, dataset-size, collection-cost or student-performance claim follows.
- The result closes **this CW/aggregate/allocator version** as the immediate candidate. It is not a
  statement that pairing information is useless in general, and no parameter, threshold, teacher,
  formula, group or seed was changed after results were visible.
- No thresholds were relaxed and no rerun searched for a favorable verdict; the negative result stands.
- The 1,000-shuffle bank is a descriptive input perturbation, not a permutation significance test.
- A favorable screen would have permitted *designing* a downstream utility test only; none exists.
