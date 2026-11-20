# Synchronized visual replay qualification — operator guide

Status: CPU PREPARED, NOT LAUNCHED, NOT AUTHORIZED.
Exact future run: runs/synchronized_visual_capture_20261016.
Prepared digest: 74b9ddfe977af9a40323548e4ca7d3cea5bc0aaa1322c44bf9f80ba599b04e58.

## Purpose and limits

Replay the recorded 130- and 36-control sequences from the same two development cuts, with fresh synchronized dual-camera observations. No re-planning, teacher/student query, reset, new root or training. This creates candidate recovery windows only. The source traces stop at first joint success and cannot satisfy the original stable-hold demonstration gate; no automatic data admission or downstream learning is enabled.

The old runs/privileged_native_cut_feasibility_20261015 remains complete and closed. It must never be restored through its old launch/resume entry to perform this capture.

## Proposed resource envelope

166 control attempts / 8,300 substeps, at most 170 newly rendered image pairs, 4 native restores, 4 backend initializations, 1,200 cumulative worker seconds checked at safe boundaries. An admitted at-most-six-control chunk, checkpoint or owned cleanup may finish after the time boundary. Clean pause waiting/resource admission queue is excluded; crash wall gaps are conservatively charged. Unknown uncommitted physical work is preserved and refuses retry. No free action replay or new quota is allowed.

There are 170 logical stored observation pairs: two genuine historical pre-cut frames plus 168 new observations without pause. At most two resumed-current re-renders fit the proposed rendered-pair allowance. Every H6 window uses two consecutive observations and six executed actions from the same new run.

## Controls

Use the six root BAT files named 发车/暂停/恢复/监控/查看/检查 + 同步视觉回放资格. Observers have no launch/STOP/resume hotkeys; Q only closes the monitor. Status/check do not create an experiment.

Canonical CLI:
powershell.exe -NoProfile -ExecutionPolicy Bypass -File operations/synchronized_visual_capture/entry.ps1 -Action check
powershell.exe -NoProfile -ExecutionPolicy Bypass -File operations/synchronized_visual_capture/entry.ps1 -Action monitor -Once

Launch/resume require the new actual user instruction; the authorization-source string only records that instruction. No authorization was issued during preparation. Frozen authorized contract and run are absent.

STOP applies to the new exact run. It is checked before restoration/chunks and after each durable checkpoint; an admitted chunk finishes at most six controls. Native state, dual-frame history, complete observation sequence, action cursor and budget are checkpointed through the existing atomic NPZ/receipt mechanism with two alternating slots. Resume archives STOP through the existing project control and consumes the same caps. A completed capture never resumes. Failed technical or exhausted jobs do not silently retry.

## Qualification and failure

The worker verifies the genuine source entry, actual NVIDIA renderer, model timestep, every native transition and physical truth against the fixed reference, actual camera health, observation timing, float32 student input encoding and the executed H6 action source. Any mismatch stops as technical invalidity, not a scientific negative. Trial-only actions cannot enter the dataset. A window-schema PASS is distinct from stable demonstration quality, student learning, independent transfer and method novelty.

The runtime result includes a saved-window audit, per-view frame hashes and immutable case NPZ receipts. Source/code hashes are checked before execution and after completion. Failed attempts remain charged.

## Actual preparation evidence

27 CPU tests passed, including fake 166-step worker completion/closure, file-backed chunk pause/resume matching uninterrupted arrays, corrupted checkpoint fallback refusing free replay, interrupted reservation reconciliation, clock accounting, source-semantic drift and authorization rejection. The fake environment generates arrays; these are not native physics or rendering trials.

Canonical prepare/check/monitor succeeded; unauthorised launch/resume/pause/worker calls returned nonzero and created neither the new run nor the frozen contract. The source bundle verifies 304 source members; one historical raw NPZ remains local with its hash recorded. No weights, environment or new raw capture is backed up.

Real NVIDIA entry, full physical replay, process-detachment of this new worker and whole-process GPU STOP/resume remain unexecuted. Existing project dispatch/native primitives are reused, with their original source identities bound by this new contract.

## V4 boundary clarification

worker.verify_entry_history compares the two actual restored RGB frames and explicitly encoded float32 joints directly against the bound source window on first entry and the saved capture's final two observations on resume, before any new control is reserved. Native/cursor parity is separately checked by the existing codec, checkpoint and replay chain. Four pixel-drift tests cover fresh/resumed entries and each camera. This adds a local assertion to an existing transitive identity chain; no real rendering drift was observed during preparation.
