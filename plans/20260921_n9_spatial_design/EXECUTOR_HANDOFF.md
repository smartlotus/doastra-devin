# N9 Execution-Agent Handoff

Read SPATIAL_EXPERIMENT_PLAN.md and EXPERIMENT_MATRIX_DRAFT.json.

## Authority

Current state is DESIGN ONLY. Prepare code only when assigned implementation; do not infer simulation or formal-launch authority from this plan. Preserve all historical runs and other Agents' work.

## Scope to implement

Six fixed checkpoints, 13 explicit conditions, 100 fresh reset seeds per cell: 78 cells, 7,800 episodes. No training. ACT A0 B1; Diffusion B10 with unchanged batch membership on resume.

## Ordered tasks

1. Complete N8 analysis closure; record remaining blockers.
2. Audit checkpoint/processor identity, demonstration support and candidate seed windows.
3. Implement the explicit-catalog N9 coordinator; the old Diffusion entry point is home-only.
4. Validate joint/target-only transforms and home restoration. Block on geometry uncertainty.
5. Freeze job and batch identities; implement atomic pause/resume and budget accounting.
6. Implement per-model absolute curves, paired differences, directional summaries and uncertainty caveats.
7. Run synthetic and state-contract tests. Prepare exact rehearsal commands.
8. When authorized, run the separate 40-episode rehearsal and document acceptance.
9. Deliver immutable final config, exact commands, test evidence and resource estimate to the planner.
10. Only after an explicit launch instruction, execute the frozen formal matrix with TUI monitoring.
11. Generate a complete or honestly partial report; stop before any new experiment.

## Critical prohibitions

Do not select best seeds, use the old 86000 development window as a new test set, inherit tau=0.8, call every shifted sample out of distribution, change batch grouping on resume, or interpret failed task feasibility as proven policy failure.

Do not overwrite N8 outputs, alter source checkpoints or expand the proposed 72-hour formal budget.

## Return package

Provide implementation paths, final matrix/config path, all identity and seed audits, geometry evidence, test results, rehearsal status, storage estimate, exact CLI/TUI operations and remaining scientific limitations.

The study estimates finite-grid spatial responses. It does not promise an operational boundary or architecture-wide superiority.
