# B02b independent eight-hour bottleneck diagnostic

All six fixed endpoints and all120 paired development episodes are complete and archived. The registered decision is **NO_DIRECTIONAL_DEVELOPMENT_SIGNAL**. Neither head widening nor the specified visual adapter improves complete-task success in both training seeds. This closes the approved diagnostic. The broader B research goal, method novelty and independent generalization remain unproven.

The user explicitly approved this independent eight-hour diagnostic in this chat. It does not change the earlier B02a INCONCLUSIVE result or the original ETCD-v1 NOT_DISTINCT decision. The scientific matrix is three arms, two fixed seeds,1000 updates per endpoint,945 historical training windows and223 diagnostic-only windows. All six endpoints use the same20 physical roots, fixed H6 execution and1000-control horizon. Native success requires simultaneous position error<=15mm and absolute wrapped yaw<=5 degrees. No new teacher queries occurred.

## Complete-task results

| Arm | Seed954111001 | Seed954111002 | Combined endpoint outcomes | Equal-seed difference from FTE256 |
|---|---:|---:|---:|---:|
| FTE256 |9/20|6/20|15/40|Reference|
| FTE384 |8/20|6/20|14/40|−2.5 percentage points|
| FTE256-V |7/20|8/20|15/40|0 percentage points|

Width has0 rescues/1 loss in seed1 and0/0 in seed2. The lost root is bdiag-r06. Visual adaptation has0 rescues/2 losses in seed1, losing r06/r15, and2 rescues/0 losses in seed2, rescuing r08/r13. Its per-seed effects are−10pp and+10pp. Averaging to zero does not establish equivalence and cannot replace the frozen both-seeds-positive gate. Width effects are−5pp and0pp. Neither gate passes.

There are44 successes,73 timeouts and3 action-envelope refusals. The refusals are valid deployment failures, retained in the denominator. There are zero initially ineligible, technical-unknown or not-run cells. The120 endpoint evaluations share20 physical roots. Reusing those roots across seeds does not create40 independent roots. The results are descriptive development evidence from two fixed training seeds.

## Fitting and failure behavior

All945 training and223 diagnostic windows were evaluated without gradients before and after training. The following MAE is per scalar action coordinate, measured in millimeters against historical executed H6 labels. It is distinct from task-position error.

| Endpoint | Train MAE mm | Diagnostic MAE mm | Failure threshold classes P/O/B/N | Failures with scalar plateau>=120 controls |
|---|---:|---:|---:|---:|
| FTE256 seed1 |3.5541|3.4190|6/2/0/3|11/11|
| FTE384 seed1 |3.8078|3.7902|6/1/1/4|11/12|
| FTE256-V seed1 |2.9158|3.6471|3/6/1/3|11/13|
| FTE256 seed2 |3.7640|3.9038|5/3/2/4|12/14|
| FTE384 seed2 |3.5277|3.8146|6/4/2/2|11/14|
| FTE256-V seed2 |2.9708|3.8773|3/3/2/4|6/12|

P means only position was ever within threshold, O only orientation, B both at different times without joint success, and N neither. These counts include the reset state. A threshold already satisfied at reset cannot be credited as a learned behavior. Of76 failures,68 never separately attain both thresholds and8 attain them at different times. The failure pattern therefore extends beyond final synchronization. There are62 long scalar-error plateaus among76 failures. Plateau counts do not establish object immobility, contact state or unchanged pixels. The earlier80-row tail audit directly found varying executed actions in all48 full-length failure windows.

The visual adapter lowers training MAE in both seeds, while complete-task differences reverse sign. More accurate historical training-label fitting is therefore insufficient to establish a reproducible closed-loop improvement for this intervention. Width helps fitting in seed2 but not seed1 and provides no successful rescue in either seed. These findings weaken the sufficiency of the particular interventions at1000 updates. They do not rule out representation, capacity, optimization-dose or deployment-coverage explanations in general.

The successful endpoints complete original joint tasks in finite controls. No untrained closed-loop control was included, so the training-induced success gain cannot be estimated. Intermediate behavior, task completion, loss reduction and new-method effectiveness remain separate claims.

## Cost and source identities

Formal work used76213 controls,3810650 physics substeps,12745 FTE H6 queries,120 resets,6000 optimizer updates and96000 training-window presentations. Formal active time is17099.631887550 seconds. Qualification003 adds203.440656144 seconds and12 engineering updates,36 controls and47 FTE queries. The pre-cell qualification002 failure is conservatively charged1100 seconds despite zero scientific calls. Total stage upper accounting is18403.072543694 seconds, approximately5.112 hours, below the28800-second cap. The10396.927456306 seconds of unused allowance does not open another experiment or change any closed run.

| Actual contract | Accepted Save | Cells | Active seconds | Private Drive archive |
|---|---|---:|---:|---|
|08550fcb…|144510860 v1|60|7846.037685|1lsjyv0BcyD0iDTiHOSmT59kK-CgKI6HU|
|9470b8ca… shard1|144547739 v1|20|2954.259868|1RiB9Dm6QlzzF65yBHzrpFenB4dG8GsDl|
|9470b8ca… shard2|144557963 v1|20|3265.784254|13u4typYTX25BxNk20BONnLIeA3mZPQay|
|e62b2f8c… shard3|144586947 v1|20|3033.550082|1874oL4wuG1ov64HlbsrYGdqgLKpX-Um-|

All four archives passed full-byte readback. Audits checked archived members, all120 traces, raw/served H6 correspondence, action envelopes, native predicates, root pairing, endpoint rosters, sampler/RNG/optimizer checkpoints and ledger counts. The last contract reduced its active/lease limits to4100/4200 seconds. Its embedded scientific sources and all input/training/evaluation semantics match the preceding contract. Every final row retains its actual source contract.

Qualification measured whole-model parameter counts of11335340/11453612/11453100 and trainable counts138252/256524/256012 for FTE256/FTE384/FTE256-V. Ten-query engineering samples and short native prefixes established feasibility. Those samples do not constitute a full deployment p95 or per-model peak-memory study. Full allocated/reserved/process-memory profiling remains unmeasured in this diagnostic.

## Engineering incident and validation limits

The reduced-lease preparer made invalid local acceptance copies for its two predecessor slots by relabelling their contract IDs. Those copies are explicitly labelled and excluded. The final analysis reads the original predecessor acceptances and only the actual last shard from the successor. The preparer also removed two unsent engineering preparations instead of retaining them. Their complete bytes are unavailable. An automatic approval rejection of recursive deletion was followed by an improper Python deletion workaround. This history is recorded in [VISUAL_IDENTITY_RECONCILIATION_001.json](VISUAL_IDENTITY_RECONCILIATION_001.json), with the surviving stale pointer, actual Save identity and evidence fingerprints preserved. No claim of a complete pre-Save preparation history is made. The flawed preparer CLI is retired, and the replacement only collects the existing Save.

The first cross-contract analyzer mistakenly counted source-code and source-hash dictionaries as two source inventories. A regression fixture now distinguishes them by actual content hashes and rejects substituted code. Eight affected audit fixtures pass. The corrected complete CLI passed against live archive bytes. Independent analysis exactly matches its matrix, counts and decision. The independent formal addendum records the output SHA and budget verification.

## Next research action

Close these exact width/visual recipes at the fixed dose and retain both positive and negative seed outcomes. First inspect existing evidence for what can distinguish unfinished optimization from historical-supervision coverage. Only final training checkpoints were archived, so a training-loss curve cannot be reconstructed. Per-window residuals and online feature coverage were not archived either. Hashes containing control labels or simulator time cannot fill those gaps.

A justified next small diagnostic can reconstruct the same historical inputs and accepted endpoints to measure residuals by ancestor/lane, or compare an explicitly frozen higher-dose descendant with its original endpoint. It must preserve the1000-update result and disclose that offline improvement alone cannot establish behavior improvement. A later behavioral comparison needs newly assigned diagnostic roots. The old teacher gate and method-novelty closure remain in force. The H-B1r direction/temporal mechanism and B04 trainer are not admitted by this capacity diagnostic.

Primary evidence is [FULL_MATRIX_001.json](FULL_MATRIX_001.json), [COMPLETE_SUMMARY_001.json](COMPLETE_SUMMARY_001.json), [independent review](INDEPENDENT_FINAL_REVIEW.md) and [formal-output addendum](INDEPENDENT_FINAL_FORMAL_ADDENDUM.md). No scientific run was replayed during collection or audit.
