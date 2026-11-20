# Evidence reconciliation

- Source: diag_002/CHUNK_PREDICTIONS.csv, offset 0 only; 4,613 samples, all from train/validation.
- The prior PHASE_AXIS.csv has 1,664 rows: 52 episodes x up to 8 phases x 4 axes. It lacks episode_id, so repeated phase/axis rows are episode-level, not one all-data aggregate.
- PHASE_AXIS_BY_EPISODE.csv now preserves partition, episode ID, seed, phase, axis, and per-episode counts/metrics.
- PHASE_AXIS_AGGREGATE.csv recomputes metrics from per-frame predictions. n_frames is the sample-weighted denominator; episode_count and equal-episode macro MAEs are also reported.
- No test samples were opened or used.
- TEST_EVIDENCE previously described all 18 tests as having no optimizer or simulation. Inspection shows the suite includes a four-update CPU ACT optimizer/recovery test (with preflight and stop patched inside the test) and a no-render MuJoCo geometry/reset test. It does not launch GPU, render, or query N9. The test evidence file has been corrected.
- The user states N9 is not running and resources should be free. This agent did not verify that statement because current scope forbids N9 status/process/lock access. P4 remains blocked under the plan resource gate.
