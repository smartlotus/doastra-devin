# Teacher-state frozen-action physical effects

Status: implementation in preparation. Saved inputs verified; branch primitive/fixture tests and native data-copy API verified separately. No formal contract, real teacher-state reconstruction, simulation, or launch authorization.

## Scientific question and selected design

At the known B teacher-path state636, do four fixed N33 H6 predictions produce the same local physical effect as the archived teacher H6? The purpose is to connect target-coordinate error to actual block/EE behavior before choosing new fitting versus learner-visitation work. The existing closed N33 replacement recipe and Base/Residual ranking pilot remain closed; N34 six-action priming remains deferred.

Selection is post-hoc on an already inspected, already supervised teacher path. One state and four optimization descendants are not independent confirmation. The experiment cannot establish overall B failure causation, autonomous recovery, transfer, a new learning method, or publishable effectiveness by itself.

Five fixed arms: teacher, control6101, candidate6101, candidate6102, control6102. Teacher first is a technical positive control; it must reproduce the archived636–642 trajectory before other arms execute. No best endpoint selection or additional point/helper-length search. Each arm executes at most six physical control actions, with the original15mm AND5deg terminal rule; retain only actually executed lanes. No learned policy or encoder call is required.

## Inputs and replay identity

`SAVED_INPUTS.npz` contains636 old physical commands (600 source actions plus36 archived teacher actions), five six-lane physical proposals, and the teacher's expected control-boundary truth through642. `INPUT_PREPARATION.json` binds24 current input files and all original N33 source identities. Teacher636 label exactly equals original executed636:642 actions and original raw query[1:7]; four model proposals are the already audited physical_prediction index6. No new prediction was made.

The renderer must reconstruct the real two-frame636 input and reconcile its physical fields, not silently substitute cached images. Legacy ten fields include warmstart but omit parts of complete MuJoCo integration state. New branching must use independent native MjData copies, full mjSTATE_INTEGRATION, model target fields, wrapper counters/current observation and RNG. Readonly external env_gym_ee.py confirms physical targets are float32 absolute mocap XY; the step path does not explicitly clip actions or implement a separate IK solver. It advances fixed substeps and uses the original success predicate. Do not confuse predicted target displacement with observed EE or block displacement.

Current `branch.py` captures/copies the full native integration state, verifies no snapshot/model/RNG mutation, restores wrapper/input and applies bounded original controls. It retains actual targets/mocap, integration states and full block/EE/error traces. Fixture tests cover repeated independent branches, early terminal lanes and corruption refusal. The native copy test uses synthetic MjData without mj_step/reset/render/policy; neither proves actual636 reconstruction or teacher replay.

## Observable effects and decisions

Report all five arms individually: signed block XY, block net/path displacement, initial/final distance, signed/absolute yaw, actual EE trajectory, each original float32 target, exact control count and terminal reason. Motion alone is not beneficial task progress; do not add a score or post-hoc action-error success threshold. Fixed_Jaw step-end flags do not establish a complete contact history.

- Teacher fails replay identity: technical failure, stop before student arms; do not score scientific failure.
- Teacher moves block toward goal while all student chunks fail locally: supports action execution insufficiency at this selected state, but does not isolate representation/optimization/mixture cause.
- Candidate locally improves compared with matched control: local N33 component benefit; full original B failure remains and before-cut reach/feedback become useful next targets.
- Matched control locally better than candidate: local endpoint damage, not uniquely gradient interference.
- All student chunks produce comparable useful motion: reduces priority of this point's precision deficit; does not prove a unique distribution-shift cause.
- Changes cannot be ordered as task progress or position/yaw trade off: report unresolved, no favorable ranking, no expanded matrix.

## Remaining implementation and budget work

Complete the smallest actual controller: cached-prefix replay without policy queries, genuine636 input check, teacher replay admission, common native snapshot, five write-once branch commits, cumulative budget and explicit pause/resume boundary, renderer identity, source pins, independent saved-array audit, and five BAT/TUI operations. Reuse project ownership/GPU/lab exclusion; use qualified native user-context Start-Process Hidden dispatch rather than the failing WMI context. Preserve old sources/contracts and the user's run.ps1 edits.

GPU-dependent rendering must be actual NVIDIA; no new inference/training. MuJoCo state-copy verification does not imply solver computation is CUDA. Distinguish known-reset reconstruction calls from zero new reset IDs, and count prefix/replay controls separately from30 branch controls. Total real cost is UNKNOWN before permitted native qualification; old wall times are planning evidence only. Freeze a justified finite budget/attempt and reentry policy before asking for concrete run authorization. Do not launch from this plan or a web recommendation.

The next user approval must concern a complete, bounded, reviewable qualification/scientific run. The32-output approval is exhausted; no new simulation is covered by it. Prepare and verify all independently authorized local work first. Keep the stage-one submission package unchanged at its verified empirical scope.
