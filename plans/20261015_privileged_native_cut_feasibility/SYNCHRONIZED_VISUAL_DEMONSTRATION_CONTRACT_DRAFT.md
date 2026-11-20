# Synchronized visual demonstration contract (draft)

Status: DRAFT_NOT_FROZEN_NOT_AUTHORIZED

This document defines the missing data-collection contract identified by the saved-artifact qualification audit. It does not authorize a new run, native replay, camera capture, or downstream training.

## Purpose

Determine whether a privileged recovery controller can produce demonstrations that satisfy the existing Student636 visual input contract. The result must be a legal, auditable data artifact before any learning claim is tested.

The completed privileged run remains a reachability record. Its actions, joint state and native integration are not silently combined with frames from another run.

## Required per-step record

For every executed live control step, store:

- `cam_top`: uint8 RGB array with the exact registered resolution;
- `cam_side`: uint8 RGB array with the exact registered resolution;
- `joint_state`: float32 five-dimensional state aligned to the observation window;
- `action_xy`: float32 two-dimensional command actually applied;
- native integration state before and after the command;
- absolute step, episode identity, cut identity, controller identity and source seed;
- camera byte hashes, action hash, native-state hash and a receipt tying all fields to the same commit;
- target geometry, termination reason and whether the step belongs to a successful or failed attempt.

The first legal H6 window must contain two consecutive visual/joint frames and six future executed actions under the same normalization used by Student636. Dropped frames, duplicate timestamps, missing camera hashes or reconstructed arrays invalidate the affected unit.

## Identity and separation

The new capture must bind the task and simulator version, state generator, native initial state, camera configuration, random streams, source checkpoint and runtime source identity. Physical initial-state equivalence must be checked from saved native state, not inferred from root numbering.

Development/source demonstrations and future independent evaluation states must be separate records. The two existing cuts may be used only as explicitly labeled development/source cases if a future authorized capture replays them with synchronized cameras. They cannot become independent confirmation states.

No frame may be imported from the old Control, DDPM100 or Student636 runs to repair a missing field. A new capture with a different observation receipt is a new data identity.

## Qualification gates

The saved-array audit must prove:

1. every action is finite float32 and inside the registered action box;
2. every camera and joint window is present, finite and correctly typed;
3. every H6 label is an executed action, not a planned or trial-only action;
4. native integration, camera hashes and action hashes are temporally aligned;
5. success and failure receipts are complete, including rejected or interrupted attempts;
6. source-generation controls, trial controls, live controls, restores, wall time and GPU time reconcile without silent refunds;
7. no downstream training or automatic dataset admission occurs before the gate passes.

The gate may return `PASS_DEMONSTRATION_QUALIFICATION`, `FAIL_MISSING_VISUAL_INPUT`, `FAIL_IDENTITY_OR_ALIGNMENT`, `FAIL_ACTION_OR_NATIVE_CONTRACT`, or `TECHNICAL_INCOMPLETE`. A failure is preserved and is not converted into a scientific negative result.

## Cost and authorization

Budget values remain UNKNOWN until a separate preflight measures synchronized camera capture and controller throughput. Any future contract must predeclare candidate attempts, trial controls, live controls, camera frames, native restores, wall-clock and GPU ceilings. Failed attempts remain charged.

Current authorization covers this draft, offline schema checks and code preparation only. New native execution, camera capture, new states, privileged demonstrations, GPU training or student evaluation require a new explicit user instruction and a frozen contract. Automatic downstream is false.

The offline implementation is research/privileged_native_cut/visual_qualification.py with the current-run wrapper reports/privileged_native_cut_feasibility_20261015/audit_synchronized_visual_contract.py. The wrapper currently returns FAIL_SYNCHRONIZED_VISUAL_GATE for both saved cases, preserving the missing-camera evidence rather than fabricating a repaired sample.

The proposed replay-only planning envelope is recorded in SYNCHRONIZED_VISUAL_CAPTURE_CONTRACT_DRAFT.json. Its 344 live-attempt ceiling is explicitly a non-authoritative planning value derived from the closed run; it must be remeasured and frozen only after a new authorization.
