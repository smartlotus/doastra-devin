# N27 proposal: matched learning from one demonstrated angular recovery

Current preparation is [RESEARCH_PLAN_V2.md](RESEARCH_PLAN_V2.md), revised before contract freeze after the full N26 audit qualified both successful teacher recoveries. This earlier single-source proposal remains historical. No N27 run was launched from it.

## Status and motivation

This is a concrete preparation plan, not implemented code, a frozen contract or a launched experiment. N26 is retained BUDGET_EXHAUSTED with5/8 complete episodes; its whole-matrix decision is not evaluable. This proposal asks a distinct learning question from one complete paired late recovery, rather than completing or repeating its missing continuations.

N23 showed local near-aligned learning but N24 did not demonstrate transfer. N26 now supplies a successful teacher continuation from the fixed first angular case while the student failed from the same initial bank input and full cut state. Does adding its angular action supervision permit local recovery, compared with spending the same updates on the prior supervision? Data coverage is a competing explanation, not an established cause. One state cannot prove generalization or novelty.

## Fixed inputs and intervention

Use all50 SHA-pinned contexts of `reports/banked_rotation_20261012/ANGULAR_LEARNING_SUPPORT.json`, the original teacher conditioning encoder and original ActionStats. There are295 legal executed lanes; the final raw16[1:7] label has only lane0 supervised. Preserve genuine RGB/joints; no policy resampling, padding supervision, failed demonstration, unfinished teacher episode or altered historical hash. Encode these archived observations without denoising calls. Freeze the manifest, feature bytes, bank inputs, source endpoint/checkpoint bytes and normalization before training.

For each fixed optimizer seed6101/6102, clone its exact N23 masked endpoint, AdamW at actual step3200, Python/NumPy/Torch/CUDA states, and both persisted `sampler_rng.original` and `sampler_rng.late` cursors. Create a matched control and candidate, each receiving exactly200 new updates: four trainings,800 updates total, AdamW3200->3400. Do not modify or retrain retained N23/N18 endpoints.

Keep batch64 dense groups =384 contexts, SmoothL1 beta0.02, original learning rate/weight decay/head/precision and per-context legal-coordinate masked loss. Both arms draw the same dense groups and the same192 old late contexts from their restored independent samplers at each update. Control retains192 dense+192 old late contexts. Candidate replaces the last96 old late contexts with96 angular contexts, leaving192 dense+96 old late+96 angular. The angular sampler is an independent persistent generator with seed = optimizer seed+200000. Draw it in both arms and apply its selections only in the candidate, keeping cursor histories equal. This changes the supervision mixture; it is not a pure intervention on yaw or dataset size.

## Fixed local evaluation

Evaluate four new endpoints under original H6 on two already used known states after600 saved source actions: the N26 first angular case20292018 and the earlier N23 known recovery20287007. Eight bounded continuations total, each at most400 actions after its cut. Reuse the corresponding genuine N26 formal/native bank inputs and full physical arrays, with exact source-prefix and cut-state admission. All four endpoints at a given state receive the same first archived input; subsequent queries use healthy live images. No new resets or teacher action query, action helper, horizon change or endpoint selection.

Freeze all evaluation bank/source mappings before training; neither test state is independent. The angular state supplied training data, and the retention state was supervised earlier. Successful recovery therefore means a local learning result only. Preserve all outcomes.

Register `angular_local_learning_signal` only if both candidate seeds succeed on the angular state, at least one paired angular control fails, and there is no control-only retention success. Any other complete healthy pattern closes this exact mixture/update version as `angular_local_gain_not_established`. Invalid or missing work is unqualified, not a scientific negative. No extra seed, updates, context selection, coefficient adjustment or repeated evaluation after inspecting the result.

## Bounds and engineering acceptance

Proposed stage caps: features120s; each of four trainings120s; evaluation360s, total960 active seconds. Estimated execution2–6 minutes after preparation, subject to real native throughput; freeze these bounds only if a bounded rehearsal supports them. Zero new teacher denoising calls. Do not spend a new N26 completion budget. A separate engineering rehearsal uses at most120 seconds, no teacher denoising, and already used inputs only.

Before dispatch: CPU tests must refuse invalid masks, wrong source optimizer counters, sampler-state loss, completed-run resume and incomplete decision matrices. A real training STOP after4 updates/resume to8 must equal uninterrupted8 in head, AdamW, all three sampler cursors and all random states. Verify both banks with a short paired native serving test and provenance instrumentation. Check cumulative budgets and manual STOP throughout; preserve committed endpoints. A crash loses only work after the last atomic checkpoint and remains charged conservatively. Implement an append-only repair mechanism for necessary future operational fixes without scientific input or budget drift.

Provide distinct Prepare/Launch/Pause/Resume/Status BATs, a read-only TUI showing real PID/creation identity and current stage heartbeat, and detached GPU-serial workers. A missing worker must be shown as stopped even if a persisted state says RUNNING; observation does not mutate state. Do not add a recurring scheduler.

## Next decision

After a complete raw audit, a positive local result justifies separately designing a bounded new-state development comparison. A null result stops this exact data/update mixture and motivates analyzing representation/optimization versus the imitation target, using saved features and trajectories first. Do not re-open N24's closed recipe or call either local fitting or engineering PASS a method/generalization result. PushT-only goal authorization applies after complete implementation, appropriate verification and contract freeze; CubePlace/P2 remains outside this conversation.
