# N26 operator guide

## Current status: complete after the authorized time-policy correction

N26 is now **8/8 COMPLETE**, with the complete audit and result in `reports/banked_rotation_20261012/authorized_completion/`. Elapsed-time limits were changed to advisory estimates by direct user instruction; the original nominal cap, exhausted receipts and cumulative ledger are preserved. The complete run must not be resumed again. Use `查看N26弹性续跑.bat` or `监控N26弹性续跑.bat` to inspect the completed run. Scientific work bounds and manual STOP were retained. See `docs/RUNTIME_TIME_POLICY_20261012.md` for the mechanism.

## Historical note before that correction

Current exact run: `runs/banked_rotation_20261012`. Contract: `e818178f8c438575456af457655e7ee1b1d957bda002e0ac5a7dc4bc1a99b890`.

The run is **BUDGET_EXHAUSTED**, with5/8 committed episodes. It must not be resumed, duplicated or prepared again to obtain missing outcomes. Original source hashes, bank inputs, time cap, attempted calls and all archived query bytes remain authoritative. Status and monitor operations remain available.

| BAT | Purpose |
|---|---|
| 查看N26配对旋转参考.bat | Inspect persisted pipeline state and actual owner/dispatcher identity |
| 监控N26配对旋转参考.bat | Open the read-only TUI; Q closes only the monitor |
| 发车N26配对旋转参考.bat | New run entry; refuses the existing identity |
| 恢复N26配对旋转参考.bat | Exact-run resume entry; refuses the exhausted budget |
| 暂停N26配对旋转参考.bat | Scoped pause request; no current worker needs pausing |

The second worker PID40184/creation1791773183.8034475 exited after the budget stop. A stale heartbeat label alone is not proof of a live worker. Do not delete owner/lock records or STOP files. The existing owner protocol archives dead owner records on authorized re-entry.

Scientific evidence and limits: `reports/banked_rotation_20261012/N26_RESULT_REPORT.md` and `N26_RAW_AUDIT.json`. Next learning preparation: `plans/20261012_angular_supervision/RESEARCH_PLAN.md`; it has no runnable launch yet. N27 is a separate supervision question, not N26 recovery.
