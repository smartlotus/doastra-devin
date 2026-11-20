# Learning repair test evidence

- Command: .\extensions\manipulation_lab\scripts\run.ps1 test-learning
- Result: 18 tests passed (OK) in 160.162 seconds.
- The suite includes the preserved two dataset-recovery mocks and six policy-diagnostics helper tests. It also contains a four-update CPU ACT optimizer/recovery-equivalence test (with module preflight and stop checks patched in that fixture) and a no-render MuJoCo geometry/reset test.
- Targeted diagnostic-helper run: 6 tests passed in 21.674 seconds before the final full suite.
- Tests used the extension virtual environment. No GPU training, renderer, full evaluation, or N9 process was started. The suite's CPU optimizer and no-render simulator coverage are fixture tests, not a P4 training arm.
