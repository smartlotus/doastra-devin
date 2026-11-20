# N8: reproducible baseline calibration before another method experiment

## Evidence that changes the next step

1. F4: the execution-aligned loss gave 1/20 versus the uniform control's 9/20 at 6101; both arms were 0/20 at 6102.
2. Increasing the endpoint to 9000 updates did not rescue that recipe: uniform 8/20 and candidate 0/20 at 6101; both 0/20 at 6102. The registered reading is `control_still_at_floor`.
3. The F3 disjoint-pool experiment is already complete: H6/H1/TE = 20/40, 5/40, 17/40 at 6101, and all 0/40 at 6102. The registered reading is `not_confirmed`. It must not be scheduled again.
4. The reference-path probe reproduced 17 of 18 F3 success states under the F4 path. This weakens a general wiring explanation for the old FTE floor on the F4 pool. It does not prove every part of the serving stack is equivalent or explain the latent pool difference.
5. The F4 training function constructs its head without explicit initialization seeding. The sampler seed alone does not make the head initialization reproducible. The source establishes this implementation fact, not the cause of the scientific negative result.

Sources: `runs/recipe_stability_20261011/RESULT.json`, `runs/pool_confirmation_20261011/RESULT.json`, `reports/ref_path_probe_20261011/PROBE_RESULT_REPORT.md`, and the retained F4 results/source.

## Question and competing explanations

Before introducing a new objective, does a fully seeded ordinary supervised head express the task on multiple retained pools? If it reaches the small eligibility threshold in all pools, an executable baseline exists for a future controlled method study. If it still collapses, further loss engineering is premature and the saved phase trajectories and matched offline errors should guide the next representation/data question.

N8 does not retroactively isolate initialization as the cause: the old initialization RNG was not recorded before construction, so no perfectly matched old initialization can be reconstructed. Two optimizer seeds are two models, not 120 independent training replicates. Retained pools are now development data, not independent confirmation data.

## Frozen design

CPU audit followed by two uniform supervised heads, seeds 6101/6102, explicit Python/NumPy/Torch/CUDA seeding before head construction, independent NumPy sampler with the same seed. Same cached dense groups, train-only action normalization, hidden256, six physical action lanes, 3000 updates, batch64 groups, lr0.0003, float32, SmoothL1 beta0.02, AdamW weight_decay0.01 (the actual old default). Fixed endpoint, no selection by success. No execution-aligned-loss arm and no new encoder/teacher data.

Four models (two seeded heads and two unchanged old FTE endpoints), three retained pools F3/F4/P7, first ten reset seeds in sorted order from each manifest, every arm H6. The pools retain both previously expressive and floor cases; no new pool is searched for a positive result. No outcome used in selecting states. Total 120 episodes, 1000 steps maximum each. Every model uses the same physical hashes within each pool. The code records low-dimensional behavior, generated chunks, executed actions, failures and actual call/wall cost.

## Registered stop/continue reading

Both seeded heads must reach at least 2/10 in every retained pool for `baseline_calibrated`. This is a low behavior-eligibility check, not evidence of generalization or a significant gain. Any one seeded cell below 2/10 returns `baseline_not_calibrated` and closes this recipe. Report per-pool per-seed paired contrasts against the old models and uncertainty without selecting a favorable pool. Missing/invalid/checksum-inconsistent evidence is a technical failure, not a policy failure.

No reading automatically trains another loss, changes budgets, chooses new seeds, adds states, or transfers to CubePlace. A future method/confirmation design must have a new hypothesis, contract and explicit launch instruction.

## Costs and operator scope

Caps: audit 15 minutes, two trainings 30 minutes each, evaluation 120 minutes; total 195 active minutes. The expected 20–40 minutes is a rough extrapolation from previous measured runs, not a promise; GPU/resource waiting is additional. CPU audit and tests are separate from GPU scientific execution. This preparation consumes no formal experiment budget and creates no formal run.

This conversation owns only PushT after its one-time P2 code handoff in the present round. The mainline can be prepared and launched independently of the P2 outcome; shared GPU/render admission remains serial. There are no physical-robot or publication actions.
