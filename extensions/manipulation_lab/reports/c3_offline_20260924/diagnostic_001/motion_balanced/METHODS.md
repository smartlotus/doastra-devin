# Teacher-frame diagnostics methods

Checkpoint: `.runtime/training/sampling_20260924_003_balanced/checkpoints/step_000500` (step 500; SHA-256 `3c82806fc3c196d7fb2276be578f7b63a3a4957c72ad2ad07b31fe477c8f9c6c`).

Dataset: `datasets/cube_place_cohort_a` (SHA-256 `39470405b2cebf8eb14f14d79e0729bebb7c63db68a821b4ca37c66f31c5ef96`). Model inference and metrics use all 40 train and 12 validation episodes. The bundle's split/lineage metadata is checked; held-out test arrays and traces are not opened by the teacher diagnostic.

Inference strips `action` and `action_is_pad` before calling LeRobot ACT 0.4.4 `predict_action_chunk`; policy is in eval mode, so this is the deployment latent-zero path. Raw actions are compared both before and after the evaluator's `[-1,1]` clip. Each frame is evaluated at offsets 0–15; offsets 0–3 are the four-step queue window, while 4–15 are prediction-only diagnostics.

`phase_before` is reconstructed as `approach` at frame 0 and the prior frame's saved post-action phase thereafter. This follows the expert code, which can advance phase inside `action()` before the runner stores `phase`.

The zero-action baseline is literal raw action zero. The constant median baseline is calculated only from every train-partition action. Movement strata use `abs(target)>0.2` for diagnosis only. CSV metrics report counts and leave empty movement groups null.

The posterior diagnostic uses three fixed frames per episode and calls ordinary LeRobot `forward()` with action labels, in training mode; its reconstruction/KL outputs are not deployment predictions. Batch-normalization buffers and RNG state are restored after this probe. The modality permutation probe uses eight midpoint frames per partition and is only an input-sensitivity check.

The command-target tracking gap is reconstructed from the recorded action deltas and reset target and compared with measured `ee_pose`. The command target is not saved in traces and is absent from student observation fields. A discrepancy is a POMDP/observation candidate, not by itself proof of a defect.
