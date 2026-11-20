# Sampling execution development test evidence

## Final targeted runs

| Command | Result | Scope |
|---|---|---|
| `& .\extensions\manipulation_lab\scripts\run.ps1 test-learning --% -p test_sampling_training.py` | 1 passed in 274.623 s | Four CPU optimizer updates total: control 2, pause 1, resume 1. Final model tensors, loss sequence, sampler RNG and nested optimizer state match exactly. |
| `& .\extensions\manipulation_lab\scripts\run.ps1 test-learning --% -p test_sampling.py` | 8 passed in 0.312 s | Candidate starts, uniform RNG compatibility, branch selection/replay, subset/source summary, and test-partition isolation. |
| `& .\extensions\manipulation_lab\scripts\run.ps1 test --% -p test_sampling*.py` | 19 passed in 1.206 s | Offline comparison formulas/negative cases, v1/v2 spec compatibility, branch-local controls, GPU gate logic, exact-run pause command, two-arm read-only TUI. |
| `& .\extensions\manipulation_lab\scripts\run.ps1 test --% -p test_operator.py` | 14 passed in 6.564 s | Existing operator behavior and TrainSpec backward-compatible defaults. |

The G1 fixture uses a temporary development run, CPU only, and patches resource preflight inside the fixture. It exercises the real ACT optimizer and branch-local STOP boundary. It does not mock the optimizer and is separate from the GPU E3 arms described below.

The comparison tests use synthetic predictions and metadata. They cover tail padding, empty movement groups, near-zero uniform baseline handling, candidate probability accounting, exact allowed configuration differences, missing final checkpoints and incomplete update counts. The comparison has not been run on trained arms because no P4 checkpoints exist.

## CLI checks

- `& .\extensions\manipulation_lab\scripts\run.ps1 sampling-monitor --% --spec reports/sampling_validation_20260923/analysis_004/EXPERIMENT_SPEC.json --once` rendered both arms as `WAITING` without creating run directories or control markers.
- `& .\extensions\manipulation_lab\scripts\run.ps1 compare-sampling --% --help` exposed the explicit `--uniform-run`, `--balanced-run`, `--spec`, and `--out` arguments.
- AST parsing passed for 19 changed Python files; the new baseline JSON parsed; documentation whitespace checks passed; `git diff --check` exited 0. Git printed only LF-to-CRLF conversion notices for existing Windows working-copy settings.
- Python AST parsing and `git diff --check` are recorded in `DELIVERY.md` after final verification.

No full learning suite, renderer, closed-loop rollout, or N9 inspection was performed in this development phase. The bounded GPU E3 arms and their incomplete outcome are recorded below.

## E3 run outcome

- Uniform completed 500/500 updates in 244.843 seconds.
- Motion-balanced stopped at 249/500. Its reported `seconds` was 323.890 against a 300-second cap, so it is incomplete and records a per-arm budget overrun.
- The final committed checkpoint and sampling trace for both arms pass their recorded checksums. The balanced trace has 249 updates; the uniform trace has 500.
- The offline comparator was exercised against the actual pair. It rejected the incomplete balanced arm before model prediction, did not open test arrays, and created no prediction or metric files. The recorded two-arm comparison is `incomplete` with metrics unset.
- Do not compare the arms, resume beyond the frozen budget, or restart one arm under a new name.
