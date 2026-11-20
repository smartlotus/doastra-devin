# Next information decision: inherited visual weights versus a matched untrained encoder

**Reactivated by direct user steering2026-10-13:** complete this same-structure control first, close the stage-one empirical paper, then pursue method innovation in a separate paper. The executable specification is `plans/20261013_paper_encoder_control/RESEARCH_PLAN.md`; current qualification/run facts belong to its report and exact run. The previous2026-10-12 deferral remains historical. Completed recovery/predictor versions are not reopened.

## Status and unresolved question

This is a prospective implementation decision, not a frozen executable contract or a launched experiment. Original P1,DDIM25 and R3M remain COMPLETE. Their saved results and scientific identities are unchanged.

The code inspection identifies an additional confound beyond pooling width: the original teacher uses a shared ResNet18 with GroupNorm,a32-keypoint SpatialSoftmax,64-dimensional learned projection and ReLU. Four frame/camera outputs plus two joint states give266 conditioning dimensions. ImageNet/R3M use ResNet18 BatchNorm with globally averaged512-dimensional outputs and a2058-dimensional head input. Thus ImageNet-to-teacher weight replacement cannot be called a matched intervention. The installed DiffusionRgbEncoder explicitly rejects combining pretrained backbone initialization with BatchNorm-to-GroupNorm replacement. Dropping BN buffers or copying convolutions would create another changed recipe.

Evidence: the SHA-pinned teacher config at the protocol's existing read-only model path; installed read-only DiffusionRgbEncoder constructor; project TeacherConditioningServer and original BC build path. No external environment/model/source file was modified.

Question: does inherited trained visual conditioning improve the compact policy beyond the benefit of the same encoder architecture/preprocessing alone? This is narrower than determining whether task pretraining beats ImageNet under every matched architecture.

## Selected minimal intervention

Retain the exact teacher conditioning graph,GroupNorm,spatial pooling/projection,224-pixel input route,two-frame/two-camera ordering,teacher observation normalization and266-input FTE action head. Compare the already committed trained-FTE endpoints with two new heads trained on one fixed untrained instance of that identical visual graph. Freeze all visual parameters; do not sample teacher actions or train the visual encoder.

The untrained visual initialization will have one explicit prospective initialization seed42001; it is a fixed comparator realization,not a searched seed or a replication population. Retain optimizer seeds6101/6102,exactly3000 full-stage updates each,original24/four episode split,945/223 legal H6 windows,original labels/action normalization,batch64,AdamW lr3e-4/zeroWD and normalized SmoothL1 beta0.02. Keep head initialization and sampler order identical to the original FTE recipe by resetting/capturing head RNG separately from encoder construction. Do not inherit pilot heads or use validation outcomes to select endpoints.

Evaluate the two new heads on the retained100 P1 physical states,200 episodes. Reuse original FTE outcomes for paired context after proving identical physical-state fingerprints and compatible live serving semantics. This is a later retained-pool mechanistic comparison,not independent confirmation. Fix H6/1000 controls and simultaneous15mm/5deg success. No new test states become training examples.

Proposed work ceiling:6000 action-head updates,1168 cached input windows,200 valid evaluations,33400 base student calls plus400 replay allowance,zero online teacher denoising queries. An efficacy timing comparison is not necessary for this attribution question; do not add a latency campaign by default. Elapsed time is advisory; manual STOP and exact resume remain effective. The final machine contract must encode these scientific limits before launch.

## Reading fixed before implementation/evaluation

Primary estimands:trained FTE minus untrained-encoder policy separately for6101/6102. Compute paired reset bootstrap95% intervals with the existing10000-draw/seed7301 procedure and exact McNemar tests with a separate two-contrast Holm family. Report every outcome without seed pooling or endpoint selection.

- If both pointwise paired intervals have positive lower bounds,record support that inherited trained visual weights add capability beyond this same-graph untrained comparator. This does not isolate particular visual layers,prove task-specific versus generic pretraining superiority,or characterize random-encoder population variability.
- If either interval spans zero,record unresolved attribution at this fixed budget. Do not equate a null result with equivalence or automatically add seeds/updates.
- If the untrained comparator achieves comparable or better capability,the attribution narrative weakens even if original FTE--BC recipe contrasts remain positive. Preserve that result; it changes the paper's scientific interpretation.

For each endpoint report approach/contact/rotation/endgame trajectory categories under the existing definitions,including successes and representative failures selected by a fixed rule. Existing raw physical trajectories should answer behavior; new documents/checks are not evidence of learning.

## Qualification before any formal launch

1. Exact original observation/preprocessing path and trained-reference feature identity on saved genuine training windows; only the untrained visual weights differ. Verify actual266 conditioning width,all parameter shapes,unchanged joint coordinates/labels,and no denoiser residency.
2. Pin full untrained visual initialization before head training; separate encoder and optimizer RNG streams. Verify head step-zero and sampler order against the original FTE construction using recorded/derived evidence with its exact limits.
3. Use existing checkpoint/owner/ProjectLock primitives,independent worker,read-only monitor and named launch/pause/resume/status BATs. Training safe boundary is an optimizer update; serving safe boundary is a committed episode. Recomputed unfinished work stays counted.
4. Genuine bounded STOP/resume and serving qualification before freezing; native fixtures do not become formal evaluation observations. Reject construction/identity faults rather than assigning behavioral failures or changing hashes.

## Scope and decision value

This closes a specific interpretation gap,not a new algorithm claim or a guarantee of RA-L significance. It has more information value than repeating the negative R3M GAP recipe because it holds the architecture and conditioning route fixed. If qualification shows that this comparison cannot hold those variables fixed,it must not be launched as a matched control.

No broader prior grid,additional optimizer seeds,disjoint-pool confirmation,real robot,cross-task/RL experiment or other chat's mainline is included. The current paper's audited draft/data package remains usable while this limited question is prepared. Full teacher pretraining provenance remains unknown.

## Preliminary time estimate

The completed R3M evaluation ledgers record1036.6532s and739.4645s for the two100-episode stages,29.60min combined. That is actual serving/rendering evidence,not a GPU utilization estimate. A new200-episode H6 student comparison on the same host is provisionally30--45min,subject to the native probe and concurrent resource waiting. The two R3M cached-head trainings together took200.31s; a matched266-input head is expected to be a minor fraction of the cycle rather than its dominant cost.

Implementation and genuine qualification are estimated at1--2h; serving30--45min; raw audit/statistical integration and manuscript review30--60min. Allow roughly2--4h for the proposed next bounded cycle under ordinary resource availability. This is a prospective work estimate,not the remaining time of a running worker or a guarantee of the broad publication Goal's completion. No new worker exists yet. Re-estimate after actual native throughput/code qualification; preserve advisory-time/manualSTOP semantics.
