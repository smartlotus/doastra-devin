# C010 proposal: matched-dose parent replay for parent6102

Status: NATIVE870_ONLY_SELECTED_PENDING_METRIC_BINDING; execution disabled. C006–C009 remain closed. No C010 feature extraction, model inference, training or simulation has run.

## Question and smallest identifiable intervention

Does replaying the successful parent6102's saved actions preserve the known native870 behavior better than ordinary replay when the corrective dose is held identical? C009 found ordinary-success/corrective-failure under both existing supplementary streams for this parent; parent6101 is excluded because its two-arm pattern changed with the supplementary stream.

Two new heads, both initialized from exact parent6102 AdamW3600 and trained200updates to3800 with the fixed C009 alternate supplementary seed506101. Restore exactly the same inherited four sampler streams, head/AdamW/global RNG and384 original contexts. No third stream or seed search. Keep existing C009 B endpoints as historical baselines.

- Matched-dose control:384 original +48 corrective +48 ordinary replay contexts per update.
- Parent-replay intervention:384 original +48 corrective +48 successful-parent replay contexts per update.

The two heads isolate the content of48 replay slots while matching the reduced corrective dose. A single intervention head compared only with the previous96corrective head would confound adding retention replay with halving corrective exposure. This dose-control is necessary for attributing a retention change to parent replay. Both arms have9600corrective and9600anchor exposures over200updates; same total480contexts/update and optimizer/loss as C009. No coefficient sweep or post hoc mixture change.

## Exact replay material and ordering

Use only the C008 parent6102's saved genuine query histories and actually executed actions, from870→922. It has nine H6 queries: eight execute all six actions; the final query executes only four and is excluded. Thus the replay memory has exactly8legal H6 contexts from one known trajectory/state lineage, not8independent demonstrations. Supervision is **student-parent self replay**, never simulation_expert or independently successful teacher data. For every context, bind raw two-frame RGB/joint input SHA, native pre-state, six predicted/executed lanes and source receipt/NPZ SHA. Extract at most8frozen266-dimensional features with the unchanged encoder; no new rendering, physical prefix, root, teacher query or relabeling.

For each200update batch, consume the same96uniform draws and full96permutation from the sole prespecified506101supplementary stream. First48uniforms select corrective windows with the unchanged round-robin root balancing at a corrective cursor advancing48. Last48uniforms select the anchor pool: original ordinary replay root-balanced in the control, the8parent windows within their single source root in the intervention. Apply the same full96permutation. The four inherited streams are independent of this split and remain identical to their C009 B states after200updates. Neither pool size nor arm consumes extra random draws. Save complete initialization and final identities, optimizer and sampler/global RNG, with25update checkpoints. Unknown uncommitted optimizer/physical/forward/getter work closes technically without free replay.

## Retention measurement and interpretation

Each new head receives one fresh-backend continuation on the exact native870 state with real strict getter/input/native equality, unchanged H6 and first15mm/5degree joint success or absolute1000. Compare continuous terminal distance, yaw and joint error g first, then binary success and first-hit step. Compare intervention minus matched-dose control and both against the C009 corrective baseline. Success stopping times differ; terminal deltas are not fixed-time causal effects.

- Intervention succeeds and matched-dose control fails: supports a local benefit of successful-parent replay at the same corrective dose, conditional on the correction-target criterion below.
- Both succeed: reducing the corrective dose/ordinary mixing already suffices locally; no unique parent-replay retention benefit established.
- Both fail or intervention alone fails: no retention benefit; close this intervention, no extra seed/dose/retry.
- Any mismatch/hash drift/unknown work/cap exhaustion: technical closure; do not call missing results student failure.

Interpret once after both heads and every registered measurement complete. No automatic independent confirmation, new home pool or method-validity claim. Known-state self replay is a baseline intervention, not novelty by itself.

## Critical decision needed: what counts as preserving the corrective target?

Current authorized inputs establish the retention state and supervised corrective data; they do **not** include a completed correction-behavior evaluation of the C009 B endpoint. Lower feature-space loss cannot prove student correction skill, and unchanged loss cannot prove that skill is retained. The final contract cannot honestly label an offline-fit gate as a behavioral trade-off.

Available bounded choices for planner review:

**A. Keep the current native870-only physical scope.** Measure root-balanced masked SmoothL1 on all1005existing overlapping corrective windows for parent3600, existing C009 corrective3800 and both new heads (4020cached-feature evaluations, no new render/teacher). Define a provisional supervised-fit guard: `L_new <= L_parent` and `L_new <= 1.10 * L_C009_corrective`, where each L is the equal-root mean across12existing training roots. The10%relative tolerance is an explicit developmental heuristic fixed before evaluation, not statistical noninferiority. If a baseline supervised improvement is absent, record that limitation. Report "known-state retention plus corrective-supervision fit"; corrective **behavior** and any behavioral trade-off remain UNKNOWN. This would not fully answer the planner's behavioral wording.

**B. Permit one already opened corrective cut as a behavioral safeguard (recommended if actual correction capability is required).** Fix the first original B corrective root2306101612, source72native packet already used by C007; no new root, selection, data, home or teacher. Evaluate the existing C009 corrective B endpoint and both new heads from that same saved cut72 to original first success or absolute1000. This adds exactly3continuations, at most2784controls/465H6calls. Do not choose another root if the baseline fails. If the baseline succeeds, preservation requires intervention success on that same cut; intervention retention success plus corrective failure is a concrete local behavioral trade-off. If the baseline fails, no established corrective ability can be claimed retained or lost; report the absence of baseline ability and close that inference. One trained-root behavior is not generalization.

Choice B expands the physical states beyond the planner's literal "native870" wording. It therefore needs the planner to select this scientific scope before executable preparation. Human local experiment standing authority still applies; this is a missing scientific comparison definition, not another request for human launch permission.

## Finite proposed caps

Both choices:2heads×200=400optimizer attempts; ≤8new conditioning windows;0new root/reset/teacher/search/data acquisition. Native870-only evaluation≤260controls/13000substeps/44H6calls. Logical output≤512MiB,256MiBatomic reserve and512MiBresidual floor. Up to10backend constructions/6encoder loads/4strict restores, with at most one aggregate normal durable-boundary resume allowance. No unknown-work replay.

If A is selected:total activity≤1200seconds (features/fit120,training480,retention600); rendered pairs≤264; cached correction-fit evaluations≤4020. If B is selected:total live≤3044controls/152200substeps, ≤509H6calls, strict restores≤10, rendered pairs≤3054, backends≤16, encoder loads≤10; activity≤1800seconds (features/fit120,training480,retention/corrective behavior1200). These include the single existing C009 endpoint's new corrective-cut measurement; no new baseline training. Final caps must be bound to the chosen scope and actual resources before launch, not retrofitted to outcomes.

## Next step

Planner chooses A with explicit corrective-behavior UNKNOWN, or B with the one fixed already opened cut. Then issue one targeted webpage counterevidence review, bind exact source feature/model/native/code identities, verify the split sampler onCPU and execute only the agreed finite new run. The executor has prepared this reviewable scientific proposal; no C010 execution is enabled.

## Planner scope selection (2026-10-16)

The planner selected A: literal native870-only physical evaluation, no extra cut/root continuation. The two matched-dose arms and exact96uniform/permutation consumption were accepted. The corrective behavior and behavioral trade-off remain UNKNOWN. The expanded3044-control option is rejected and cannot enter an executable contract.

A metric-label inconsistency is pending correction before webpage review: the planner called the proposed correction-window loss guard a native supervised-retention guard. The original L formula applies to the1005corrective training windows. Applying L_new<=L_parent to the8parent self-replay windows would compare against the parent's near-zero self-label error, not a behavioral retention threshold. The proposed precise resolution is: primary retention remains genuine closed-loop native870 first15mm/5degree success and continuous distance/yaw/g contrasts; L_corr and its10%guard are exploratory supervised-fit proxies only, never correction capability or a behavioral trade-off. This distinction has been sent to the planner for exact binding. Execution stays disabled and no model/feature/physical computation has occurred.
