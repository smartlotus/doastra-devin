# UU remote protection delivery, 2026-10-18

## Implemented and deployed

The user explicitly authorized extending the project-only write scope to the
HZVPN bypass list and one current-user logon guard task in this conversation.

- Added eight existing UU program paths to HZVPN's `AppInfo` table. Readback
  found all nine intended paths, including the previously present launcher.
- Kept all previous entries and settings. A local exact-row rollback receipt is
  `.runtime/uu-remote-guard/hz-change-20261018-120401-64ce7fc2.json`.
- Registered `UU-Remote-Guard-28389`, using the existing Anaconda `pythonw.exe`,
  current-user interactive logon, highest run level, no runtime limit, and
  bounded scheduler restart. An elevated worker produced real UU process path
  and creation-time observations independently of the installing shell.
- Implemented diagnostic/status/read-only monitor, guard stop/start/remove,
  explicit UU service recovery, transactional bypass apply and exact rollback.
- Automatic recovery is deliberately limited to observable service/host
  failure. A running host with ambiguous application/connection failure is
  reported as unknown. It is not automatically declared disconnected or killed.

## Verification

- Recovery and SQLite unit tests: 12/12 pass. Coverage includes network loss, active
  sessions, unknown IPC/session state, service identity, cooldown/hour/day
  limits, clock reversal, observation gaps, persisted counters, idempotence,
  exact rollback, and missing-database refusal.
- All three PowerShell scripts parsed successfully; `probe.ps1` also executed
  against the actual installed UU processes and service.
- Installed signed UU CLI echo and device status succeeded; no reported device
  sessions at those observations. This does not prove incoming-session coverage.
- Finite independent non-recovery worker PID 43916 ran three 30-second cycles
  and naturally exited. A second worker was rejected by the actual Windows file
  lock. Fixed duplicate-start diagnostic handling after that check.
- Installed elevated worker observed all exact UU service/host paths. Guard
  stop made its scheduled task return to Ready; the four original UU PIDs
  (24764, 30468, 43216, 7596) remained unchanged. Restart uses the same task.
- No UU service restart, VPN shutdown, adapter reset, DNS/proxy mutation,
  research process control, training, or simulation was used for verification.
- An initial fixture exposed Python SQLite connections remaining open after a
  transaction context; explicit closing fixed the Windows file-handle issue.
  The final fixtures pass with all handles released.

## Pending verification

- HZVPN has to reload the changed bypass list. The user was asked to fully exit
  and reopen the native application, then reconnect. Database readback alone
  does not prove the running VPN core loaded the changes.
- A remote controller must test an actual UU session after activation. The
  current observation establishes local service/IPC readiness only.
- No real UU hang or physical network interruption was injected, no administrator
  service-recovery action was exercised against live UU, and no reboot/logoff
  test was performed. Long-term stability and recovery of an online-looking
  but unreachable host remain unproven.
- WinHTTP's existing localhost proxy remains a possible dependency, not a
  confirmed cause. A future active Clash/TUN requires its own exclusions.

## Exact handoff

Read `README.md` for design, commands and limits. Read local `status.json`,
`owner.json`, `recovery-state.json` and the named task for current state. Use
`Status.bat` for age/exited flags. The source backup receipt records the remote
branch/SHA separately; Git does not back up HZVPN settings or install the task
on another machine. The research owner's shared `.ops/PROJECT.md` is preserved.
