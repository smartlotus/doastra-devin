# Next bounded diagnosis: nonlinear accessibility of task geometry

Design only at this checkpoint; no probe network has been fitted or actor changed.

Question: the calibrated center/FTE corpus supports positional linear readout but not a useful yaw sin/cos advantage. Does a small nonlinear readout recover yaw information from the same frozen266-dimensional conditioning? This separates one decoding-capacity explanation from a linear probe's limits;neither outcome can prove information-theoretic sufficiency/absence.

Reuse the exact calibrated corpus and grouped split specified by `probe_geometry.py --calibrated-only`:all80 center/FTE trajectories on20 inspected resetIDs,firstfour held out/rest16 training. No source mutation,new physical episode,teacher query or encoder/actor update. Preserve the failed all-control linear result and subset rationale. These known development groups are not independent confirmation.

One fixed initialization seed6101,two128-wide LayerNorm/GELU hidden layers,nine geometry outputs;exactly2,000 AdamW updates,lr0.0003,zero weight decay,batch256. Standardize inputs/targets from training groups only. Sample reset groups uniformly then contexts within group,so long failures do not receive an incidental larger weight. Fixed endpoint only;no hyperparameter selection on the four held-out groups. Preserve attempted-update budget,optimizer/RNG/sampler checkpoint and STOP at an optimizer boundary;nominal elapsed time advisory. Use the existing project discrete-GPU/runtime/monitor discipline if implemented.

Primary descriptive metric:equal-reset yaw sin/cos RMSE versus the fixedridge0.3906357738 and constant0.3986233985. Lower than both gives `nonlinear_yaw_access_signal`;otherwise `nonlinear_yaw_access_unresolved`. Report all geometry/motion outputs and per-reset errors. This label concerns this diagnostic,not student success,new method effectiveness,novelty or an independent test. No automatic actor training,more probe seeds or longer fitting follows.

If nonlinear yaw access is recovered,the frozen representation remains a viable foundation and a subsequent method should test execution/action-compatibility learning with a genuinely discriminating new contract. If not,controlled representation/readout interventions or stronger observability diagnosis become relevant;do not assume the encoder lacks yaw solely from this failed finite readout. Actual subsequent-budget choice must use the probe result and closest-method literature. The stage-one paper is already complete and is not reopened by this plan.
