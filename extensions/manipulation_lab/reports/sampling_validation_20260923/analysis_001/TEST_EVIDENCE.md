# Sampling validation test evidence

## Scope

All commands ran from the project root and exercised only `extensions/manipulation_lab`. No GPU, renderer, formal evaluator, or N9 state was accessed. The CPU checkpoint/resume fixture patches the module's resource preflight and stop probe inside the test; it is a small isolated fixture, not a P4 experiment.

## Final targeted runs

| Command | Result | Coverage |
|---|---|---|
| `& .\extensions\manipulation_lab\scripts\run.ps1 test-learning --% -p test_sampling.py` | 8 passed in 0.108 s | Candidate windows, uniform RNG compatibility, motion branches and replay, empty/unknown contracts, subset/source-summary integrity, train/validation-only verification |
| `& .\extensions\manipulation_lab\scripts\run.ps1 test --% -p test_operator.py` | 14 passed in 1.275 s | Operator freezes all `TrainSpec` defaults, including new sampling fields |
| `& .\extensions\manipulation_lab\scripts\run.ps1 test-learning --% -p test_sampling_training.py` | 1 passed in 59.542 s | Two-update CPU control versus pause/resume, identical sample trace and checkpoint identity, episode/start provenance, trace hash |

Additional read-only checks:

- Verified the real subset manifest against the existing bundle and source action array. Episode `078b9f6ad66e1d92a7bc`: 88 frames, 17 candidate starts; candidate hash `add07f456f869fb29378fbe5b611ca1c8e74c36f9e5f3c6c1c376bb8eec1b4b4`; manifest hash `87a6d4259d42058f583cd5559558cfc833c97ea74352664deddfef6fa593ebd1`.
- Python AST parsing passed for the eight changed source/test/script files.
- `git diff --check -- extensions/manipulation_lab` exited 0. Git emitted only existing LF-to-CRLF conversion notices for modified tracked files.

The sampling training fixture performs four CPU optimizer updates total: control 2, paused 1, resumed 1. It uses a temporary train-only subset and validates against train/validation files only. It is not the 500-update uniform/motion-balanced comparison.

## Earlier attempts and corrections

- The first `test_sampling.py` run had two assertion-message mismatches. Assertions were aligned with the implementation's explicit error wording; the sampler tests then passed 8/8.
- The first CPU sampling-training fixture referenced a nonexistent `.runtime/datasets/learning_dev16_v1` fixture. It failed before training began. The fixture was corrected to the existing `datasets/cube_place_cohort_a` bundle.
- The next CPU fixture run completed temporary training but failed in its final assertion because `file_hash` was not imported. The test imported that helper and subsequently passed 1/1.
- A final subset-manifest hardening check was added after those earlier results: it now rejects episode-summary drift in addition to candidate-list/hash drift. All three targeted groups above were rerun after that change and passed.

## Interpretation limits

These tests establish code contracts and recovery replay only. They do not establish that motion-balanced sampling improves dx/dy, that either model clears the fitting gate, that the policy grasps or lifts a cube, or that a research claim is supported. P4 and S4–S7 remain unrun.
