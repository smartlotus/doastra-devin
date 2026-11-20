# S4 frozen specification delivery

## Status

**S4 complete. S5/P4 training not started.** This stage froze the bounded two-arm design after the user clarified that N9 is paused and the manipulation branch must remain separate. No N9 files, STOP controls, or process command lines were read or changed during this S4 pass.

## Frozen evidence

- Experiment spec: [`EXPERIMENT_SPEC.json`](EXPERIMENT_SPEC.json), SHA-256 `d6b94c5bbdb21dc2fc3d44ddfb06536034849d00be6d8d067cd85675830eba5c`.
- Candidate seed audit: no collision for model seed 85201, sampler seed 85202, or arm-order seed 85203 across 12 `manifest.json`/`TRAINING_REPORT.json` records in the module development-training root and the known prior ACT run. CPU fixture seeds 85101/85102 remain excluded.
- Uniform and motion-balanced arms were separately initialized on the NVIDIA GeForce RTX 5060 Laptop GPU with the same model seed and exact same initial parameter hash: `6c9ebdce5b51c12af00b8057c78850bc309dbc7854461765a61d62494010c0b2`.
- Dataset bundle, original-train stats, subset manifest, action source, candidate set, complete train specs, per-arm training identities, module code identity, and LeRobot runtime identity are frozen in the spec.
- The S4 GPU snapshot showed 0% utilization, 7888 MiB free, no manipulation-lab worker lock, and no existing planned run directories. The only compute-app row was the Codex ChatGPT app with memory reported as N/A.

## Limits and next stage

No optimizer updates, training arms, evaluation, or closed-loop resets were run. S5 is not ready yet: the current branch runtime still reads the parent project's STOP/campaign lock and scans Python processes. To keep this work independent from N9, make stop/lock handling branch-local, add targeted tests, then re-freeze the code identity and check GPU use immediately before S5. Do not clear a parent STOP or stop a mainline process to make the branch proceed.
