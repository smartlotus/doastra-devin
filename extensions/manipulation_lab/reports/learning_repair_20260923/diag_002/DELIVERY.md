# Learning repair execution delivery

## Completed

- Captured the source, checkpoint, and dataset baseline in [BASELINE.json](BASELINE.json). It is marked partial because the N9/mainline resource snapshot was not inspected under the active user boundary.
- Completed P1 interface checks in [CONTRACT_AUDIT.json](CONTRACT_AUDIT.json) and recorded ACT loss semantics in [LOSS_SEMANTICS.json](LOSS_SEMANTICS.json).
- Completed P2 teacher-frame diagnostics for all 40 train and 12 validation episodes using CPU inference with the frozen step-3000 checkpoint. The strict train/validation-only run verifies only those source traces; held-out test arrays and traces were not opened by this run.
- Preserved per-episode, per-phase, all-offset, and per-sample outputs. No held-out test samples were used for inference, tuning, or metrics.
- Wrote the falsifiable P3 hypothesis and one-factor experiment proposal in [HYPOTHESIS.md](HYPOTHESIS.md).
- Ran the full module learning suite after implementation: 18 tests passed in 160.162 seconds.

The earlier [diag_001 package](../diag_001/) is preserved. Its first-pass P1 source-integrity verification opened all bundle members, including held-out test traces, only to verify source/cache identity; it did not run inference or compute test metrics. [diag_002](./) is the authoritative P2 run: its partition-scoped verifier reads only train and validation episode arrays/traces, and test membership is used only as bundle metadata for split-integrity checks.

## Findings

P1 passed for observation[t] -> action[t] -> observation[t+1], train-only normalization, normalize/de-normalize round-trip (maximum absolute error 5.96e-8), cached/evaluation observation equivalence (maximum difference 0), chunk tail masks, and LeRobot's actual four-step queue/reset behavior.

No source defect was established in those paths. The full teacher-frame report shows that the trained policy does not beat zero-action or train-median baselines on horizontal axes, while vertical and gripper predictions improve. The command-target/actual-EE gap and low sensitivity to shuffled inputs leave multiple explanations open.

## Not done

- No ACT training arm, rollout, rendering, or formal evaluation was started.
- P4 is blocked because its P0 resource gate requires inspection of N9 STOP, locks, and processes, which the current user instruction forbids. No bypass or mock of production resource checks was used.
- No student-learning or generalization claim is made. The original 0/20 paired closed-loop result remains valid.

The 18-test suite includes a four-update CPU ACT optimizer/recovery-equivalence fixture and a no-render MuJoCo geometry/reset fixture. Both are unit/integration checks inside the extension; the optimizer fixture replaces module preflight and stop checks. They are not a P4 model-comparison run.

## Re-entry

To continue P4 while keeping N9 untouched, provide a resource attestation that satisfies the plan without requiring this agent to inspect N9 state. Then run only the predeclared uniform-versus-motion-balanced development comparison within the 500-update/300-second-per-arm limits. Preserve the current checkpoint and all reports.
