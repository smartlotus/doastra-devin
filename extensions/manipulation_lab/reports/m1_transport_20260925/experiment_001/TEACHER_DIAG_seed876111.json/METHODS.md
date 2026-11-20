# Teacher-frame diagnostics methods

Checkpoint: `.runtime/training/m1_v1_seed876111_20260925_001/checkpoints/step_001000` (step 1000; SHA-256 `679800df0ef1ea16d71c0356e2eb284aa3d1e0e5282577887eaef8dfeac2a247`).

Dataset: `datasets/m1_transport_20260925_001` (SHA-256 `2c5d395fbda5387df6a700ec4203c64ebae15319065f2e66d3148d2197cc4c28`). Model inference and metrics use all 12 train and 4 validation episodes. The bundle's split/lineage metadata is checked; held-out test arrays and traces are not opened by the teacher diagnostic.

Inference strips `action` and `action_is_pad` before calling LeRobot ACT 0.4.4 `predict_action_chunk`; policy is in eval mode, so this is the deployment latent-zero path. Raw actions are compared both before and after the evaluator's `[-1,1]` clip. Each frame is evaluated at offsets 0–15; offsets 0–3 are the four-step queue window, while 4–15 are prediction-only diagnostics.

`phase_before` is reconstructed as `approach` at frame 0 and the prior frame's saved post-action phase thereafter. This follows the expert code, which can advance phase inside `action()` before the runner stores `phase`.

The zero-action baseline is literal raw action zero. The constant median baseline is calculated only from every train-partition action. Movement strata use `abs(target)>0.2` for diagnosis only. CSV metrics report counts and leave empty movement groups null.

The posterior diagnostic uses three fixed frames per episode and calls ordinary LeRobot `forward()` with action labels, in training mode; its reconstruction/KL outputs are not deployment predictions. Batch-normalization buffers and RNG state are restored after this probe. The modality permutation probe uses eight midpoint frames per partition and is only an input-sensitivity check.

The command-target tracking gap is reconstructed from the recorded action deltas and reset target and compared with measured `ee_pose`. The command target is not saved in traces and is absent from student observation fields. A discrepancy is a POMDP/observation candidate, not by itself proof of a defect.
