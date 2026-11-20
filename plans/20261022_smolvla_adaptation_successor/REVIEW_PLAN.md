# SmolVLA scientific successor for scope review

Status: proposal only; no new allocation, model call, optimizer update or native reset. The prior real3+1 loop has passed and its L4 was released. This proposal does not reopen that attempt.

## Question and fixed design

Test whether correctly pretrained SmolVLA acquires observable PushT behavior on the existing legacy data. Compare the untouched pretrained Base with adaptation checkpoints from the same fixed recipe. No matched random-initialization arm is registered, so this cannot establish the causal value of pretraining or a cross-architecture ranking.

Reuse exact parent hashes in REGISTERED_MAPPING.json:166 training episodes/19,840 frames,21 validation episodes/2,985 frames,21 sealed development-test episodes/3,098 frames. The split sets are disjoint; train statistics use exactly the166 training episodes; the63 validation anchors come exactly from the21 validation episodes. Do not shift labels or use validation/test frames in gradient updates. The sealed set is not a historically untouched independent test set.

Keep seed18102030, batch1, Adam1e-4/wd1e-10, fixed1000-step cosine horizon, clip10, qualified mixed parameter dtypes with native BF16 autocast, frozen VLM, expert/projection updates, true2D maskedloss, chunk16/execute6/flow10. All endpoints use the same train-only processors and language-before-tokenization path. Engineering updates are excluded; start again from the pinned pretrained Base.

## Stages and exact new compute

| Stage | New optimizer updates | Validation forwards | Formal episodes / maximum controls |
|---|---:|---:|---:|
| Backend qualification | 0 | 0 |0; separate excludedseed18102999:1reset, at most3controls |
| Base0 | 0 |63 |12 /12,000 |
| Adapt250 |250 |63 |12 /12,000 |
| Conditional continuation |750 |126 at500 and1000 |12 at1000 /12,000 |

The total registered formal ceilings remain1000updates,252validationforwards,36episodes,36,000controls,6012chunkqueries and60,120flowsteps. The existing backend diagnostic is separately bounded to1excludedreset/3controls, at most3queries/30flowsteps. No additional engineering optimizer qualification is proposed: reuse the actual3+1 receipt.

The native gate must use the pinned PushT XML/assets and MuJoCo/EGL backend, both224RGB cameras, qualified strictBase/portableprocessor path, actuator/qpos mapping, absoluteXY postprocessing, exactmocap write/fixedZ and0.1s control order. It is NOT yet passed on L4. Stop before formal roots on failure. Do not repeat an UNKNOWN reset or switch simulator to rescue the result.

Use the12registered roots18103000..18103011 at endpoints0/250/1000. Materialize each full native initial state at Base and bind the same state across endpoints. Reset inference RNG per original seed18102032+rootid. Preserve all12rows; initial-success rows are excluded from the primary denominator without replacement. Invalid proposed actions stop that episode before physical write and remain in the denominator/evidence. Any nonfinite model/physics stops the whole pilot. SimulationXY bounds stay[-1,1], no clipping; historical empirical bounds remain OOD diagnostics and old third-step failure remains unchanged.

## Outcomes and promotion

Report task success at the original joint position<=15mm AND absolute yaw<=5degrees, success count/actual validn plus12registered, final position/yaw error, paired distance changes, block displacement, legal-action rate, empiricalOOD and every invalid/abort row. Keep raw normalized/proposed/servedactions, chunk IDs and native state/time. Retain original sparse losslesscamera audit frames and all input hashes; do not claim every input image is recoverable.

At250 require all identity/numerical/freeze/loss/save gates, candidate legal-proposal rate>=95%, and allregistered root evaluation subject only to original safety stops. Also require either net>=2paired successes, or all12validpairs with>=8distance improvements of at least10mm and>=4candidate block displacements of at least10mm. No offline-loss-only promotion. Failure closes at250 with no extra750, seed search or recipe rescue.

The original phrase normalized paired distance gain has no explicit denominator in the source contract. The JSON proposes a reporting-only formula using Base final distance, with zero denominator UNDEFINED; this requires review and does not enter the behavioral gate. No method threshold is added.

## Saving, resources and release

Retain every completed50-update recovery generation on Drive, with required named0/250/500/1000milestones and complete optimizer/scheduler/RNG/sampler/config/stats/budget state at recovery boundaries. Verify each object by provider full-byte SHA before declaring the manifest committed; allow only one unconfirmed generation and preserve the original300s lag stop. No deletion of historical results or old local two-slot retirement policy on cloud.

The observed trained capsule is~619MB;21initial/50-step generations plus named checkpoints and traces are compatible with the existing32GiB output reservation, subject to actual checks. Keep the existing8GiB VM disk floor, nativeBF16 L4, actual availableRAM/VRAM gates and provider quota. Current user policy has no artificial CU/time cap. Actual credential expiry still governs stop-new-work/save/release. Do not hold a VM during plan review.

No reliable250/1000runtime estimate exists: the engineering run used different batches and substantial deployment/persistence time, and native endpoint throughput is unmeasured. Native qualification must record actual timing. If the next complete unit cannot fit the real credential/save window, stop at a valid boundary and retain evidence; any new allocation/continuation is explicitly scoped, not a blind replay. SameVM fresh-process recovery is proved; crossVM numerical recovery and long unattended proxy changes are not.

## Required implementation mapping before execution

1. The old fullPilot and native qualifier still directly call older loader/processor construction. Bind them to the strict500/199 bridge and portableprocessor that actually passed, rather than rerunning loader audits.
2. Replace the old3-call qualification-file expectation with explicit consumption of the actual main3/replay1 receipt; never fabricate an old receipt or silently add engineering updates.
3. Use the accepted Windows kernelV3/directpublication/providerAPI host in a new independent scope. Do not retain old Drive-mount, stale-cost, cancelled wall-cap or two-slot cloud semantics.
4. Preserve formal counters, exact sampler,50-step persistence and the existing behavior gate. Verify only affected wiring and real backend qualification; no new platform qualification campaign.
5. Handle current-route observation/release under the original exact owner identity; the prior controller route failure is retained and not claimed as unattended recovery.

R0 should specify the actual execution scope after reviewing these mappings: backend-only gate, Base/250stage and conditional750continuation boundaries. This file authorizes none of them.
