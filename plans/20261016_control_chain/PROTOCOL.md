# C013 control-chain feasibility audit

This is a read-only audit of the already recorded C011 trajectories. It does not
instantiate MuJoCo, render, run a rollout, train, call a model, search thresholds,
or modify any run, checkpoint, ledger, or source outside this project.

The single question is whether the recorded chain

`XY target -> actual end effector -> block motion -> task target`

contains an observed reachability or command-to-motion mismatch that can explain
the 3 successful and 21 failed continuations. The audit also reports the declared
action interval and the observed action envelope. It preserves all original SI
coordinates and the C012 convention that task success is `dxy <= 0.015 m` and
`yaw_error <= 5 degrees`; that task criterion is not promoted to an end-effector
tracking tolerance.

Missing named contact events, contact forces, or a certified kinematic workspace
remain `UNKNOWN`. XML declarations are static source evidence only; they are not a
new physics or IK validation.
