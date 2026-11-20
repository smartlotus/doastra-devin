# PushT runtime time policy

Authority: the user's direct instruction on2026-10-12 says elapsed-time limits must not stop work merely because shared resources make it slow, and requests a redesigned mechanism. This supersedes elapsed-time caps as automatic stop conditions for this chat's ongoing PushT execution. Scientific work bounds and manual control remain explicit and unchanged. CubePlace/P2 is outside this scope.

## Distinct conditions

| Observation | Classification | Action |
|---|---|---|
| Verified exclusive resource owner | Resource waiting | Queue with a live heartbeat and waiting duration; preserve the owner and run |
| Live worker with advancing committed units | Slow execution | Recompute ETA from actual throughput; nominal elapsed time is advisory |
| Live worker without recent progress | Possible stall | Inspect heartbeat, attempted calls, files and telemetry; do not infer death from time alone |
| PID/creation identity absent | Technical interruption | Preserve submitted units, diagnose and resume the same run after integrity checks |
| Invalid pixels, corrupt artifacts or identity mismatch | Evidence/technical refusal | Preserve the failure and repair only through a verified admission; do not relax scientific validity |
| Fixed calls, updates, episodes or action bound reached | Scientific work boundary | Preserve the complete or partial result; do not add work automatically |
| Complete valid comparison misses its registered rule | Scientific negative/uncertainty | Apply the unchanged rule and stop that recipe; slow execution alone is not a method failure |
| Manual STOP | User pause | Save at the existing safe boundary; no automatic policy clears it |

Record cumulative elapsed time, stage computation/serving time, verified resource waiting and technical interruption separately where measurable. Unknown intervals stay unknown or conservatively accounted; do not report idle time as measured GPU computation. Preserve old nominal caps and prior exhausted receipts as historical evidence. A new authorized time policy is append-only and visible in the run and TUI; old contracts and hash records are not edited.

Research units remain fixed. N26 still has two states, two cuts, two policies,8 episodes,<=400 continuation actions and288 attempted DDPM100 calls. Replaying a committed query uses its archived logical input and raw output with full-physical/joint/checksum verification. It does not make a new teacher call. Unsubmitted sampling remains charged. Completed episodes and query bytes are never replaced to gain another chance.

## N26 implementation

The original frozen N26 runner is unchanged. A separately SHA-pinned adapter binds a direct-user-authorized time-policy addendum to `runs/banked_rotation_20261012`, keeps the1200-second nominal cap in the ledger for provenance, and disables its time-only refusal. The original cumulative1201.6645 seconds and176 attempts remain. The original time-triggered BUDGET_EXHAUSTED receipt is archived through the authorized controller; a scientific query-cap receipt is never consumed by this operation.

Use `恢复N26弹性续跑.bat` for exact-run continuation and `监控N26弹性续跑.bat` for read-only monitoring. `暂停N26弹性续跑.bat` invokes the existing scoped pause. Worker ownership, resource exclusion, query limits, input validation, action provenance and final registered reading stay in the existing implementation. No competing pipeline database, recurring scheduler or watcher is introduced.

Complete and audit N26 before any N27 launch. Later PushT stages adopt the same distinction between advisory elapsed time and fixed scientific work. This policy changes completion timing, not experiment size, scientific thresholds or the interpretation of invalid evidence.
