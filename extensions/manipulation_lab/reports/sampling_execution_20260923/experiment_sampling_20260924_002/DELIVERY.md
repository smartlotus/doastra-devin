# Sampling experiment 002 delivery

## Status

**E2 frozen; E3 incomplete; E4 comparison not performed.** The code and safety work is complete. The uniform arm finished 500 updates. The motion-balanced arm stopped at 249/500 with a reported 323.89 seconds against its 300-second limit. The paired result is incomplete, so no efficacy metrics or gates were computed.

## Executed under the frozen spec

- Experiment spec: `EXPERIMENT_SPEC.json`; two configs and run identities are bound to the same dataset bundle, train stats, subset, M set, model initialization, and runtime/code identity. Arm order was the recorded seed-85203 order.
- Uniform: 500/500 updates, 244.843 seconds; initial validation L1 0.957732, final validation L1 0.453988.
- Motion-balanced: 249/500 updates, 323.890 seconds; initial validation L1 0.957732, final validation L1 0.622827. The report exceeds the per-arm cap by 23.890 seconds; the last committed step-000249 checkpoint and partial sampling trace both pass checksum checks.
- Sampling audit: uniform selected 361/2000 starts from M; motion-balanced selected 601/996 starts from M and used 494 motion / 502 uniform branches. These frequencies are descriptive only.
- The comparator was invoked against the pair and refused the incomplete balanced arm before prediction or metric generation. `SAMPLING_COMPARISON.json` records `metrics: null`; no `PREDICTIONS.csv` or `PHASE_AXIS.csv` was generated.
- The first post-run comparator attempts exposed v2 frozen-spec field compatibility gaps. Those were fixed and tested; `COMPARISON_SPEC_002.json` binds the corrected comparator hash. The final invocation then failed closed on the incomplete update count before inference.
- Exact run reports, manifests, checkpoint receipts and full sample traces are copied into this directory. Model checkpoint weights remain under the local `.runtime/training` paths and are not included here.

## Limits and next step

The two validation L1 values have different update counts and are not a sampling-effect comparison. Do not infer student learning, grasp success, or generalization. Do not resume the balanced arm beyond its frozen budget, change its time cap, or rerun it under a new name. The 23.890-second overrun must be diagnosed in a separately authorized plan before another experiment. No closed-loop evaluation was performed.

Experiment 001 is preserved as a pre-launch freeze that was superseded when the live monitor exposed a v2-spec compatibility issue. Experiment 002 is the only run identity used. The offline comparator was corrected for v2 metadata after the arms finished and then verified to reject the incomplete pair before inference; no comparison metrics were produced.

N9 was not inspected or modified. The experiment used `resource_scope: manipulation_lab`, a branch-local worker lock, per-run pause/resume, and the branch-scoped GPU check. Test samples were not opened. See `RUN_STATUS.json` and `SAMPLING_COMPARISON.json` for machine-readable status.
