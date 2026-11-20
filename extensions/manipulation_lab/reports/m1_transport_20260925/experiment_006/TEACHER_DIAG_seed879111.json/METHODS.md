# Teacher-frame diagnostics methods

Checkpoint: `runs/training/m1_c7_seed879111_20260925_001/checkpoints/step_010000` (step 10000; SHA-256 `5aded64997ec5c40265fd7f125bca3a2ed4ac04af3879ccfa41122a255eb23f0`).

Dataset: `datasets/m1_c7_queue_20260925_001` (SHA-256 `0d09aaab8ceef6a68c963e22b2a779bce97ad94f0eec6bd5d2cb0412dfb32060`). Model inference and metrics use all 12 train and 4 validation episodes. The bundle's split/lineage metadata is checked; held-out test arrays and traces are not opened by the teacher diagnostic.

Inference strips `action` and `action_is_pad` before calling LeRobot ACT 0.4.4 `predict_action_chunk`; policy is in eval mode, so this is the deployment latent-zero path. Raw actions are compared both before and after the evaluator's `[-1,1]` clip. Each frame is evaluated at offsets 0–15; offsets 0–3 are the four-step queue window, while 4–15 are prediction-only diagnostics.

`phase_before` is reconstructed as `approach` at frame 0 and the prior frame's saved post-action phase thereafter. This follows the expert code, which can advance phase inside `action()` before the runner stores `phase`.

The zero-action baseline is literal raw action zero. The constant median baseline is calculated only from every train-partition action. Movement strata use `abs(target)>0.2` for diagnosis only. CSV metrics report counts and leave empty movement groups null.

The posterior diagnostic uses three fixed frames per episode and calls ordinary LeRobot `forward()` with action labels, in training mode; its reconstruction/KL outputs are not deployment predictions. Batch-normalization buffers and RNG state are restored after this probe. The modality permutation probe uses eight midpoint frames per partition and is only an input-sensitivity check.

The command-target tracking gap is reconstructed from the recorded action deltas and reset target and compared with measured `ee_pose`. The command target is not saved in traces and is absent from student observation fields. A discrepancy is a POMDP/observation candidate, not by itself proof of a defect.
