# SmolVLA compact pilot: authorized execution revision

Human 2026-10-18: start the real SmolVLA run and optimize/reduce checkpoints to complete within current disk. Interpreted as the already planned MuJoCo simulation pilot, no physical robot movement. Earlier prepare-only restriction superseded for this new immutable version only.

Keep scientific design from plans/20261018_smolvla_small_adaptation_pilot/CONTRACT.json: one recipe,166/21/21 episodes,train-only stats,Base/250/conditional1000 same12roots,<=1000updates,36episodes/36000controls,6012queries,252validationforwards,behavioral gate,finite wallcaps,no tuning. Do not force1000 if registered250gatefails. Old failedsmoke and all prior checkpoints remain immutable.

Current observed GPU idle7767MiBfree, no campaignowner/researchworker;RAM2.45GiBavailable, disk17,291,870,208B=16.105GiBfree. Resource conditions rechecked at actual launch. Prior2-step smoke peakGPU2.575GiB/RSS3.882GiB (working set, not additional committedRAM). Keep mixed dtypes/Adam/batch1, no change of optimizer/model.

Exact saved parameter layout:155trainable tensors,206,309,088B (0.192GiB). Adamfirst+secondmoments approximately412,618,176B. One complete *trainable-only* recovery bundle is approximately618,927,264B (0.576GiB) plus tiny RNG/scheduler/sampler/config. Frozen VLM restored from pinned existing Base cache with SHA/tied-alias/dtype verification; never silently random-init or change frozen parameters.

Proposed storage:
- Initial and immutable250/final1000 trainable-delta heads (0.192GiB each); middle500 only named evidence/rollingrecovery, no duplicate full450M-model.
- Two alternating atomic full recovery bundles containing every trainable tensor,Adam moments/scheduler/allRNG/exactsamplercursor/cumulativebudget/source/contract. New bundle integrity and manifest committed before previous generation is superseded; never delete both. Peak transient includes atomic tmp thirdbundle.
- All heads/config/processors/Base/frozen-identity references are sufficient to rebuild full policy; this is a content-addressed delta checkpoint, not self-contained without Base. Base hash is in readonly oldcache; no new fullBase copy.
- No duplicate model inside optimizerarchive. Full frozen weights never included in repeated checkpoints. Per-stepmetrics/action/native-state traces and prespecified sparse losslessRGBaudit kept, aggregateoutputcap4GiB +diskfreefloor2GiB; reserve6GiB<current16.1GiB. No unrelatedhistoricalcleanup.

Execution needs a new independent worker and restored-state qualification. Before scientific run, bounded actual GPU restore equivalence test: fixedrealtrainwindow index of firstpermutation; up to3 testoptimizer calls total (two-step continuous vs one-step save/reload + second-step continuation), compact small disposabletestoutputs retained; cap120s/0rollout. It must prove gradients/loss/params/Adam/scheduler/RNG/samplecursor agree; this is engineeringbudget, counted separately, not part of pilot learning. CPU small-model restore/atomic tests first. If fullreal equivalence test is too costly/unavailable, fail openly instead of claimingresumequalified.

Question for web scientific/decision role: accept/revise this storage-onlyprospective revision; identify any experiment/estimand changes or loss of scientific evidence; keep250behavior gate/no-data-labelchanges. Provide a concise final executable disposition. No need repeat literature/500tensorload audit. User has explicitly authorized local simulation execution; this review does not create authority. Local client owns implementation/actualtests/freezing/launch/audit. Do not require another ceremonialhumanapproval if within this instruction.
