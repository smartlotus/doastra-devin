# Mainline next-step plan after F4

> Superseded on 2026-10-11: the disjoint-pool replication proposed below had already completed at 11:07:37 (`runs/pool_confirmation_20261011/RESULT.json`, `not_confirmed`). The 9000-update diagnostic is also complete with `control_still_at_floor`. Do not relaunch either. Current mainline preparation is `plans/20261011_baseline_stability/OPERATOR_GUIDE.md`; this chat no longer treats CubePlace as a mainline prerequisite. The text below remains the earlier planning snapshot.

**Recorded:** 2026-10-11 12:46 +08  
**Status:** planning only; no new PushT launch and no new budget authorization.

## Current state

### PushT

F4 is complete at `runs/f4_learning_20261010` with all 200 planned evaluation episodes. The registered primary contrast is negative:

| seed | uniform dense H6 | execution aligned H6 | difference |
|---|---:|---:|---:|
| 6101 | 9/20 | 1/20 | -40 pp |
| 6102 | 0/20 | 0/20 | 0 pp |

The pre-registered stop rule therefore closes this execution-aligned loss recipe. The result does not establish that execution-aligned supervision is impossible in general. The old FTE reference is anomalous in this run (0/20 versus 18/40 and 21/40 in F3), and F4 did not archive chunk provenance for TE, so neither the old-deployment comparison nor the TE mechanism is accepted as a scientific finding.

Evidence: `reports/f4_learning_20261010/F4_RESULT_REPORT.md` and `F4_INDEPENDENT_AUDIT.json`.

### CubePlace

At the observation above, the resumed P2 operation `20261011_122421_residual_79f88a7a` is `RUNNING`. It is the already-authorized learnable terminal-residual operation. Do not start a second P2 operation. The committed 1000-update head from the earlier attempt is retained; the current operation must be allowed to reach its registered closed-loop unit or an explicit terminal state before interpretation.

P2 remains a separate task line. It uses ten reused development states, one optimizer seed, no independent confirmation, and no novelty claim.

## Recommended next scientific spend

After P2 reaches a terminal state, the next PushT spend should be a **new-contract, disjoint-pool F3 replication**:

1. Reuse the mature F3 execution implementation, including lane provenance instrumentation.
2. Run the same three arms: H6 plan following, H1 head-only execution, and temporal ensemble.
3. Use two fixed model seeds and a new home-state interval disjoint from G2, F1, F2, F3, and F4. The reset base is late-bound by a seed audit at preparation time; it must not be copied from an old contract.
4. Keep the F3 decision table unchanged: primary TE−H6, secondary TE−H1, paired by physical initial state, exact McNemar plus paired bootstrap, and no automatic downstream stage.
5. Archive `captured_predicted_chunks` and the executed-action provenance for every TE unit. A run without this archive cannot support a mechanism claim.
6. Close the replication if the fresh pool does not reproduce the registered pattern. Do not respond by sweeping ensemble weights or query rates.

The measured F3 cost was about 22 minutes for the complete development comparison. This is a planning estimate from an earlier run, not a completion promise or launch authorization.

## Engineering gate before that launch

The F3 code path is the preferred starting point. Do not reuse the frozen F4 closure as a launcher. If any F4 successor is considered later, create a new contract that first fixes the recorded defects: containment environment variables, progress-visible TUI binding, chunk instrumentation, real cache budgeting, CRLF BAT validation, and an append-only runtime revision chain.

## Decision order

1. Let the current P2 operation finish or report a terminal state; preserve its exact evidence.
2. Analyze P2 only against its registered decision table (`DEVELOPMENT_SIGNAL`, `NO_SIGNAL`, or `REGRESSION_BLOCKED`).
3. Prepare, but do not launch, the disjoint-pool F3 replication contract.
4. Launch that contract only after a separate explicit user instruction.
5. Keep F4 closed; do not retrain the same execution-aligned recipe or claim a method result from F4.

This document is a research plan, not a runtime owner or an authorization record.
