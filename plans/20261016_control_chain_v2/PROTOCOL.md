# C013-v2 evidence-bound control-chain audit

This revision addresses the C014 code-review findings without changing the
scientific question or historical C013/C012 outputs. It reads the same 24 stored
C011 trajectories and produces a separate result directory. It must verify every
receipt and NPZ payload SHA recorded in `INPUT_ROLLOUTS.csv`, enforce the exact
six-root/four-model identity set, validate array shapes and finite values, and
recompute the task success predicate from the loaded block/target/yaw arrays.

The analysis remains read-only. It performs no MuJoCo, rendering, policy/model
forward, training, teacher query, new physics step, threshold search, or run
state mutation. `execution_enabled=false` means experimental execution is
disabled while this offline audit is explicitly allowed.

The EE–mocap metric is a descriptive separation between recorded body origins,
not a calibrated tracking residual. Timestamp alignment is checked only through
the stored post-action count and integration metadata available in the records;
if stronger timing evidence is absent it remains UNKNOWN.
