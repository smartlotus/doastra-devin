# Matched recovery supervision did not improve both seeds

The 32 planned closed-loop evaluations are complete and audited. They share eight prospectively fixed physical initial states. Historical and recovery endpoints used the same reset within each pair, fixed H6 execution, a 1,000-control horizon and the simultaneous 15 mm and 5 degree native success predicate.

| Training seed | Historical | Recovery | Rescues | Losses | Paired net |
|---|---:|---:|---:|---:|---:|
| 954111001 | 3/8 | 3/8 | 1 | 1 | 0 |
| 954111002 | 3/8 | 4/8 | 1 | 0 | +1 |

The preregistered decision is `NO_TWO_SEED_MATCHED_RECOVERY_GAIN`. The historical action-fit constraint passed for both seeds, while the first seed did not gain any net successes. Both exact paired two-sided p-values are 1.0. The descriptive paired bootstrap intervals are −37.5 to +37.5 percentage points for the first seed and 0 to +37.5 points for the second. Both models were evaluated on the same eight starts. The eight starts, rather than 32 endpoint evaluations, are the distinct physical units. [Matched matrix and paired trajectories](NATIVE_MATRIX_001.json)

The recovery labels improved action fit on exposed continuations in both seeds. Recovery experiments reached the position band in 10 of 16 cells compared with 6 of 16 for historical supervision. Three recovery timeouts reached both thresholds at separate controls. The other six recovery timeouts and all ten historical timeouts never reached the position band. Of 19 timeouts, 17 had at least 120 controls at the final scalar-error plateau. Fifteen cells regained sampled contact within 120 controls after the first prolonged gap, including ten timeouts. This is a descriptive breakdown within the development data. [Fit results](REPORT_001.md) · [Original threshold chronology](POSE_PHASE_AUDIT_001.json)

| Changed pair | History arm | Recovery arm | Observed change |
|---|---|---|---|
| Seed 1, r06 | Timeout | Success in 322 controls | Recontact followed the trigger by 107 controls. The historical run never entered the 15 mm band. |
| Seed 1, r08 | Success in 88 controls | Timeout | The recovery arm recontacted earlier. It entered the position band at control 159 with 7.82° yaw error, left at 162 and never regained it. |
| Seed 2, r07 | Timeout | Success in 138 controls | The recovery arm recontacted later, then crossed the position threshold at control 135 and completed yaw at control 138. The historical run reached a minimum position error of 17.67 mm. |

The same three roots also provide cross-seed comparisons between a recovery success and a recovery near-miss. Two near-misses stayed inside the position band for three recorded states and one for 78. The later phase has distinct failure patterns. Recontact timing alone cannot explain the directions of all three paired changes. Snapshot contact and pose observations do not reveal contact force or intermediate substeps. The frozen source contrast also combines collection regime, teacher sampler and state coverage. [Next same-state diagnostic](../NEXT_RESEARCH_DECISION_005.md)

The four original saved versions used 20,181 controls, 1,009,050 physics substeps, 3,373 native policy queries, four same-history parity queries and 32 resets in 5,090.636 active seconds. There were no refusals, technical unknowns, optimizer updates or teacher calls. The four archives total 19,384,320 bytes and passed cloud-side full-byte readback and independent trajectory audit. The separate phase readout reused those exact archives without policy calls or new controls.
