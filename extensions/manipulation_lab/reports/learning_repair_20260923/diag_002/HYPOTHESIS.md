# P3 — Falsifiable hypothesis for horizontal action collapse

## Scope and evidence

P1 did not reproduce a defect in action/state frame mapping, cached features, normalization, padding masks, evaluation observation construction, or the ACT four-step queue. The checks are in [CONTRACT_AUDIT.json](CONTRACT_AUDIT.json). Runtime ACT source hashes match the selected training manifest.

P2 covers all 40 training episodes (3,552 frames) and 12 validation episodes (1,061 frames). It does not infer on the held-out test partition. Per-frame, phase, episode, and chunk-offset records are in [CHUNK_PREDICTIONS.csv](CHUNK_PREDICTIONS.csv), [PER_EPISODE.csv](PER_EPISODE.csv), [PHASE_AXIS.csv](PHASE_AXIS.csv), and [CHUNK_OFFSET.csv](CHUNK_OFFSET.csv).

Evidence for horizontal-action collapse:

- Absolute dx exceeds 0.2 on 4.34% of train frames; dy exceeds 0.2 on 15.57%. The train-only median for both axes is zero.
- At chunk offset 0, the trained policy does not beat a zero-action predictor on either horizontal axis. Train MAE is 0.03770 for dx versus 0.03621 for zero, and 0.15031 for dy versus 0.14864 for zero. Validation is similarly 0.03969 versus 0.03820 and 0.14994 versus 0.14828.
- On moving frames, train direction accuracy is 0.896 for dx and 0.376 for dy; validation is 0.667 and 0.415.
- Permuting state across eight fixed midpoint observations changed offset-0 actions by at most 6e-8. Permuting RGB changed mean actions by at most 4.5e-5. This suggests weak input conditioning for this checkpoint; it does not establish why.
- Expert labels are deltas from an accumulated Cartesian command target that is absent from the student inputs. Reconstructing it from reset plus saved actions gives a mean absolute gap from measured end-effector position of 3.67 mm in Z over train frames and 4.83 mm in Y during transport. This is a competing partial-observability explanation, not a proven defect.
- The ACT posterior probe has mean KLD about 0.00018 and uses action labels. It is not student inference and does not prove latent collapse.

The existing training and paired reports remain unchanged: validation L1 fell from 0.987763 to 0.365184 after 3,000 updates, but closed-loop success remained 0/20 before and after.

## Primary hypothesis

Uniform random chunk-start sampling, combined with sparse horizontal-movement labels, causes the current ACT fit to favor near-zero dx and dy. A single movement-aware sampling change will reduce teacher-frame horizontal error while all observations, labels, model settings, initialization, chunk size, optimizer, normalization, and update budget stay fixed.

This is a candidate, not an established root cause. The hidden command target and weak input sensitivity remain competing evidence.

## One-factor development experiment proposal

If P4 resource and execution gates can be satisfied:

- Use the lexically first train member, 078b9f6ad66e1d92a7bc (seed 830005, 88 frames), without outcome-based episode selection. It has only 3 dx and 14 dy moving frames, so the test has limited power for dx.
- Compare uniform starts with a 50/50 mix of uniform starts and starts whose first four target actions contain abs(dx)>0.2 or abs(dy)>0.2.
- Keep normalization, chunk size 16, action steps 4, batch size, optimizer, initialization seed, checkpoint rule, and all other settings fixed.
- Cap each arm at 500 updates and 300 active seconds. Do not extend the budget if results are weak.
- Before inspecting results, require at least 50% lower horizontal moving-frame MAE than the zero-action baseline and non-constant predictions on both axes. Report train and validation separately. This is a fitting diagnostic, not evidence that the student learned CubePlace.
- If the arm misses the criterion, reject this sampling hypothesis. Do not add loss weighting or observation changes in the same run.

## Gate

P4 was not run. The plan requires a fresh shared-resource, STOP, and process check before computation. The active user boundary forbids inspecting N9 state, locks, or processes, so that gate cannot be completed without violating the boundary. No lock, STOP, preflight, GPU, render, optimizer, rollout, or checkpoint was touched in this execution.

If the sampling hypothesis is falsified, investigate the hidden command-target observation gap as a separate task and data version. Adding that target to observations or changing action semantics requires a new observation/data contract and new data; do not patch it into the existing bundle or reuse its identity.
