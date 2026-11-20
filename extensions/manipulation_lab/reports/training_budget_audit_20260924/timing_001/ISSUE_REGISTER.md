# Issue register — timing_001

The confirmed defects below describe the source frozen in experiment `sampling_20260924_002` at the B0 audit. B1 has implemented their v2 budget/exit/report corrections. The performance candidates remain open until an actual bounded microprofile produces component timing.

## Confirmed implementation defects

- **BUD-01 — No per-update admission reserve.** The loop checks remaining budget only before starting each update. A single admitted update can cross the cap. Balanced was already at 316.578 s when the final checkpoint function sampled elapsed, 16.578 s past the 300 s cap. The exact crossing update and time spent inside its stages are unknown.
- **BUD-02 — Finalization runs after budget exit without admission.** After the loop the code unconditionally checkpoints, writes telemetry, then calls validation; the final report is written only afterward. For balanced, report time is 323.890 s; the final checkpoint sampled 316.578 s at entry, leaving 7.312 s across checkpoint serialization and all later validation/report work. The exact split is not persisted.
- **BUD-03 — Completion omits budget compliance.** `complete` is set from `step == updates`; the report has no explicit `budget_compliant`, `overrun_seconds`, or separate validation-complete status. The comparison tool separately checks elapsed, but the training report/TUI can report a full update count as complete even if over budget.
- **BUD-04 — No durable versioned active-time ledger or wall-time field.** `elapsed.json` and `progress.json` store a single elapsed value; wall time from worker creation through report is recoverable only approximately from process-create and wall-clock timestamps. They cannot separate process/setup wall span from the active timer or stage durations.

## Performance questions still open

- **PERF-01 — Balanced slowdown interval is localized but unexplained.** Its checkpoint-entry elapsed delta from step 200 to step 249 is 181.610 s for 49 additional committed updates, including checkpoint IO and intervening work. No per-step/stage samples, GPU event timings, or run logs exist. Do not assign this to the sampler, GPU contention, thermal throttling, data IO, or another cause.
- **PERF-02 — Finalization tail is not separated.** Report minus final-checkpoint-entry elapsed is 7.625 s for uniform and 7.312 s for balanced. The number includes final checkpoint serialization, trace/progress/elapsed writes, final validation, and report writes; only filesystem mtime deltas are available as approximate wall-clock anchors.
- **PERF-03 — Startup/identity preparation time was outside the old max_seconds clock.** Process-create to manifest mtime is approximately 50.447 s for uniform and 112.261 s for balanced. By code order, dataset verification, dataset wrapper creation, identity/runtime hashing, resource preflight and source archive creation precede the active timer. There is no substage evidence to divide this interval. These are approximate cross-clock values, not a causal profile.

## Safeguards for B1

- Keep experiment 002 immutable and reject recovery once its cap is spent. Define a new, versioned budget contract for new run identities.
- Stop admitting updates with a measured safety reserve inside the existing cap; commit only the last full update. Any physical operation crossing the cap remains a visible `BUDGET_OVERRUN`, never a green complete result.
- Do not start optional final validation after a budget or pause exit. Use a nullable metric plus an explicit reason.
- Preserve version-1 comparison behavior only when its required legacy fields are present; require all new version-2 budget and validation fields. Reject unknown versions and incomplete identities.
- Add atomic timing ledger and stage aggregates at existing boundaries/every ten updates; do not add per-update CUDA synchronization.
