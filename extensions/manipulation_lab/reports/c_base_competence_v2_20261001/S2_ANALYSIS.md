# S2 / C_BASELINE_COMPETENCE_V2 decision

Protocol `C_BASELINE_COMPETENCE_V2`, campaign digest `c037df0f3fac`, decided 2026-10-02T02:58:03.285688+00:00.

## Verdict

* **`BASELINE_NOT_QUALIFIED_CLOSE_VERSION`**
* scientific status: `NEGATIVE_VALID`
* technically incomplete: `False`

## Frozen single factor

TrainSpec.pretrained_backbone_weights: None (RANDOM_INIT) versus ResNet18_Weights.IMAGENET1K_V1 (PRETRAINED_INIT); nothing else may differ

Gate (frozen before results): `{"each_candidate_seed_min_successes": 10, "each_candidate_seed_of": 50, "mean_advantage_over_matched_control_min_pp": 10.0}`

## Data version

* pool `c_base_v2_cohort_20261001`: status `QUALIFIED`, attempted `48`, accepted `48`, base families `48`
* bundle sha256 `100262943cef72f2795c1a54c817af2171a35032640e4a6adbab7fe354607146`
* existing families excluded from reuse: 12

## Episode accounting (plan 04 section 3)

| model | arm | seed | planned | eligible | budget-partial | technical | not started | successes | rate pp | receipt |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| PRETRAINED_INIT_seed886101 | PRETRAINED_INIT | 886101 | 50 | 50 | 0 | 0 | 0 | 0 | 0.0 | COMPLETE |
| PRETRAINED_INIT_seed886102 | PRETRAINED_INIT | 886102 | 50 | 50 | 0 | 0 | 0 | 0 | 0.0 | COMPLETE |
| RANDOM_INIT_seed886101 | RANDOM_INIT | 886101 | 50 | 50 | 0 | 0 | 0 | 0 | 0.0 | COMPLETE |
| RANDOM_INIT_seed886102 | RANDOM_INIT | 886102 | 50 | 50 | 0 | 0 | 0 | 0 | 0.0 | COMPLETE |

## Gate arithmetic

* candidate mean `0.0` pp
* matched control mean `0.0` pp
* mean advantage `0.0` pp against the frozen 10.0 pp
* every candidate seed >= 10/50: `False`
* pairing: matched control = the RANDOM_INIT model with the same optimizer seed, trained on the same pool bytes; each model gets its own disjoint fresh 50-reset window (the C01 driver's window convention), so 200 distinct fresh resets are consumed and the gate compares cell rates as plan 04 section 4 defines them

## Cost basis

* certified from measurement: `True`
* projection: `{"admitted_per_model_max_seconds": 1389, "arithmetic": "4 x (10000 updates x 0.066877 s/update + 50 resets x 3.505167 s/reset) = 3376.1 s; x (1+0.15) = 3882.5 s; + collection 138.5 s + preparation 31.6 s + probe 58.4 s + recovery allowance 300.0 s = 4411.1 s against a cap of 7200 s; admitted per-model active budget = floor((7200 / (1+0.15) - 4 x 175.3) / 4) = 1389 s", "campaign_core_seconds": 3376.113, "cap_hours": 2.0, "cap_seconds": 7200.0, "collection_seconds": 138.496, "measured_units": {"closed_loop_evaluation_per_home_reset": {"basis": "lab closed-loop evaluator, home condition only; the upper bound is run elapsed_seconds / committed episodes, so model load and one-off setup stay inside the estimate", "seconds_upper_bound": 3.505167}, "collection_per_accepted_attempt": {"basis": "lab expert collector on the new base reset seeds; the upper bound is run elapsed_seconds / attempts, so the one-off env/asset start-up cost stays inside the estimate and is never subtracted", "seconds_upper_bound": 2.885333}, "training_per_update_at_admitted_recipe": {"basis": "300 updates at the admitted recipe (batch_size=4, dim_model=128, chunk_size=16, encoder_layers=2, task_reference=goal_position_v1); per-update = max(active_seconds/updates, update-stage seconds/updates)", "seconds_upper_bound": 0.066877}}, "missing_or_unmeasured": [], "models": 4, "overhead_fraction": 0.15, "overhead_seconds": 506.417, "per_model_evaluation_seconds": 175.258, "per_model_training_seconds": 668.77, "planned_collection_attempts": 48, "preparation_seconds": 31.64, "probe_seconds": 58.406, "projected_active_hours_excluding_collection": 1.0785, "projected_active_hours_including_preparation": 1.2253, "required_components": ["collection_per_accepted_attempt", "training_per_update_at_admitted_recipe", "closed_loop_evaluation_per_home_reset"], "resets_per_model": 50, "resume_allowance_seconds": 300.0, "time_admissible_excluding_collection": true, "time_admissible_including_preparation": true, "updates": 10000}`
* cap ledger: active `3618.924` s of `7200.0` s

## Integrity

* no integrity problems

## Arm receipts

* `PRETRAINED_INIT_seed886101`: manifest value `ResNet18_Weights.IMAGENET1K_V1`, conv1 matches torchvision `True`, conv1 sha256 `3b3965901bdef70e...`, initial digest `5f344945934ce2c0...`, pool sha256 `3d9a0a493d57ca3e...`, lab identity string `random_resnet18_random_act_no_download`
* `PRETRAINED_INIT_seed886102`: manifest value `ResNet18_Weights.IMAGENET1K_V1`, conv1 matches torchvision `True`, conv1 sha256 `3b3965901bdef70e...`, initial digest `bbecbde053ccba07...`, pool sha256 `3d9a0a493d57ca3e...`, lab identity string `random_resnet18_random_act_no_download`
* `RANDOM_INIT_seed886101`: manifest value `None`, conv1 matches torchvision `False`, conv1 sha256 `c00f0d961970b014...`, initial digest `d9d12d35bf5e2e4f...`, pool sha256 `3d9a0a493d57ca3e...`, lab identity string `random_resnet18_random_act_no_download`
* `RANDOM_INIT_seed886102`: manifest value `None`, conv1 matches torchvision `False`, conv1 sha256 `5ef48b2c9469b003...`, initial digest `9640132156ba9295...`, pool sha256 `3d9a0a493d57ca3e...`, lab identity string `random_resnet18_random_act_no_download`

## What this does not claim

* spatial generalisation
* statistical significance
* that a negative here proves pretraining never matters
* that a qualified baseline is a method result

## Plan/code disagreements carried into this version

* batch size (inherited 4 vs the instruction's 8): RECIPE keeps 4 and the certification is measured, so a deliberate change to 8 re-measures and may refuse the cap
* cap definition (the frozen protocol projects excluding collection; plan 04 P-C includes preparation cost): both projections are computed and both must pass
* runtime_identity() still records the constant 'random_resnet18_random_act_no_download' even when the knob is set, so ARMS_RECEIPT.json is the proof; src/** is not owned by this task

## Historical results this stage must not repeat or reuse

* extensions/manipulation_lab/reports/c01_support_freeze_20260930/C01_DECISION.json (0/200 at this recipe; that version is closed and its pools stay exposed and unused)
* extensions/manipulation_lab/reports/rc1_pilot_decision_20260930/RC1_PILOT_DECISION.json (candidate closed negative; its queues stay unused)
