# Formal four-cell pilot draft

Status: preparation only. This file is not a launch contract and does not authorize formal training.

## Scientific question

Estimate the interaction between frozen visual-weight origin (`task` versus `random42001`) and readout package (`GAP` versus `spatial`) under one fixed GN computation graph, task data split, preprocessing, action normalization, optimizer, and action-head protocol. The estimand remains a readout-package interaction because the two readouts differ in parameter count and projection compute.

## Proposed cells and repetitions

- Four cells: `task/GAP`, `task/spatial`, `random42001/GAP`, `random42001/spatial`.
- Two paired head seeds: 6101 and 6102.
- Every readout and head is newly initialized under the frozen seed rules. The historical FTE projection is a separate reference and is not a cell.
- Training source remains the fixed 24-trajectory training split. The 4-trajectory validation split remains held out from fitting. The opened P1 pool is development only; a disjoint confirmation pool is opened only after the candidate and selection rule are frozen.
- Proposed budget: 3,000 updates per cell and head, 24,000 optimizer updates total; up to 20 development initial states per policy (160 development rollouts per head pair). These are upper bounds for planning, not observed results.

## Measured preparation evidence

The bounded rehearsal completed 128/128 updates in 18.141 seconds with 138.4 MiB peak allocated, 164.0 MiB peak reserved, and 14.8 MiB of output. It did not save checkpoints or run rollouts. The result supports implementation and resource feasibility for the small rehearsal only.

The rehearsal intentionally reused 32 windows for each cell. It therefore did not measure the full 945-window training stream, 223-window validation stream, checkpoint writes, validation passes, or rollout time. The observed cell update times varied substantially and must not be linearly promoted to a stable speed claim.

## Budget risks that remain open

1. Full feature materialisation is not yet measured. The two origins together imply roughly 894 MiB of uncompressed float32 feature maps for 1,168 windows before compression and metadata; this is an estimate, not a disk measurement.
2. Formal wall time must include full feature extraction, cache writes, two head repetitions, checkpoint writes, validation, and development rollouts. The rehearsal's 300-second guard is an in-loop check, not a process-level deadline.
3. The non-writable NumPy/mmap boundary is now fixed and verified in the full-cache run. The formal endpoint must retain this explicit copy-before-tensor path and keep the zero-warning check.
4. The current spatial/GAP capacity and MAC differences remain a scientific confound. A result can be reported as a package interaction; a pure spatial-coordinate claim requires a separate capacity-matched design.

## Stop and escalation rules

- Stop preparation if any frozen input hash, backbone hash, paired initialization, feature shape, or action normalization check drifts.
- Do not promote a cell based on loss alone. A candidate requires complete-task behavior and retention evidence before any independent confirmation.
- If both heads show no consistent full-task signal, return to mechanism diagnosis rather than adding seeds or widening the matrix.
- If a signal appears on the opened P1 development pool, keep it exploratory while the candidate and analysis rule are frozen. Only then may a separate disjoint confirmation pool be opened; P1 itself never becomes confirmation by reuse.
- Direction four remains an unexecuted conditional hypothesis. A credible direction-one development signal plus a mechanism rationale is sufficient to prepare a bounded relation-head versus capacity-matched MLP diagnostic; direction-one independent confirmation is not a prerequisite for preparing that diagnostic. A generative head remains conditional on observed same-observation action branching.

## Current disposition

`READY_FOR_FORMAL_CONTRACT_REVIEW`, `NOT_READY_FOR_FORMAL_TRAINING`.

The full-stream cache/checkpoint/validation measurement is now complete; see `reports/research_direction_20261017/FULL_CACHE_RESULT.md`. The existing rollout entry point was read-only verified as H6 with a six-action horizon, a 1000-step cap, and the established 15 mm / 5 degree success thresholds (`research/p1_closeout/evaluation.py`, `research/p1_closeout/contract.py`). The remaining gate is to freeze the formal contract with the measured stage caps before any formal training launch.
