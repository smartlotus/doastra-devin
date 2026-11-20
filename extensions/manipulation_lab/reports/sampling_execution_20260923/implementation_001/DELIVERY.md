# Sampling execution development delivery

## Completed

- G1 now checks final checkpoint model tensors, loss history, sampler RNG, and nested optimizer state for exact pause/resume equality in the existing two-update CPU fixture.
- G2 adds an explicit two-arm offline comparator. It checks final step-500 checkpoints and identities, requires sampling mode to be the only TrainSpec difference, validates the sampler trace, evaluates only the frozen train subset, and writes raw/clipped predictions, axis metrics, phase metrics, sampling-probability audit, and both decision gates.
- `resource_scope: manipulation_lab` gives the side branch local STOP handling and GPU-compute checks without reading the parent project's STOP, campaign lock, or Python command lines. The existing `shared_project` scope remains the default for compatibility.
- `train-resume` validates the exact run/source identity, archives only a verified dead worker lock for that run, then resumes from the newest committed checkpoint.
- `sampling-monitor` is a read-only one-second two-arm TUI. It reports progress, ETA, pause requests, checkpoint integrity, trace status, and branch sample counts. It caches checkpoint hashes and trace summaries. Use the exact run paths shown in the frozen spec with `run.ps1 pause` and `run.ps1 train-resume`; closing the monitor has no control effect.

The tested one-shot monitor command is:

```powershell
& .\extensions\manipulation_lab\scripts\run.ps1 sampling-monitor --% --spec reports/sampling_validation_20260923/analysis_004/EXPERIMENT_SPEC.json --once
```

For a future authorized arm, remove `--once` for live monitoring. Pause and resume templates use the exact run path printed by the active frozen spec:

```powershell
& .\extensions\manipulation_lab\scripts\run.ps1 pause --% --run .runtime/training/<exact-arm-run>
& .\extensions\manipulation_lab\scripts\run.ps1 train-resume --% --run .runtime/training/<same-exact-arm-run>
```

## Verification and boundaries

The targeted tests and CLI checks passed as listed in `TEST_EVIDENCE.md`. No test-learning full suite or real two-arm experiment was run. No model comparison, effect estimate, or new learning result exists.

The S4 spec at analysis_004 is preserved but is no longer a launchable identity after these source changes. `S4_SPEC_STATUS.md` records this. A new freeze is pending E2 resource authorization. No N9 files, controls, or process command lines were accessed or modified during this implementation phase.
