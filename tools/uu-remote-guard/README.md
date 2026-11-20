# UU remote connection protection

## Current findings (2026-10-18)

This is an independent Windows support tool. It does not load research models or
change research source, runs, or process ownership.

- Installed UU: 4.42.0.2770, signed NetEase binaries under
  `C:\Program Files\Netease\GameViewer`.
- HZVPN 1.1.24 currently uses a TUN default route through `10.0.0.1`.
- The HZVPN bypass database contains only the outer UU launcher. Eight existing
  UU executable paths are absent, including the actual `bin\GameViewer.exe`,
  host server, service, health daemon, and command-line/mux helpers.
- UU TCP connections have used both the physical address and the TUN address.
  This establishes TUN exposure, not the cause of earlier disconnects.
- WinINET proxy is disabled, but WinHTTP still points at `127.0.0.1:7897`.
  Whether UU uses that WinHTTP setting is unknown. Do not reset a shared proxy
  merely on this observation.
- UU service is already automatic and has built-in restart-on-failure actions.
  Its server also has a health daemon. Another unconditional restart loop would
  overlap these mechanisms.

## Design

1. **App routing.** Add exact existing UU executable paths to HZVPN's existing
   `AppInfo` bypass table. Preserve every existing app/domain and setting. Use a
   SQLite transaction and save a receipt naming only inserted rows. No full
   database or credentials are copied. This is a local configuration adapter,
   not an official HZVPN API; app upgrades can change the schema or behavior.
2. **Activation and verification.** HZVPN must reload its routing after the
   update. The tool does not kill/restart the VPN, alter a generated Xray file,
   change default routes, reset adapters, or clear system proxy/DNS. A live
   database membership check is not proof that the current Xray process loaded
   the list. Verify after a controlled HZVPN reconnect and a new UU connection.
3. **Observation.** Every 30 seconds, probe Windows service/process presence,
   UU CLI echo, UU reported device sessions, generic TCP connectivity and
   missing bypass paths. A local JSON snapshot and bounded rotating event log
   live under `.runtime/uu-remote-guard/`. Failed probes never trigger recovery.
4. **Bounded recovery.** After 180 seconds of continuously observed service
   failure with working network, a registered elevated guard can start an
   explicitly stopped UU service. It can restart a running service only when
   the host process is absent and the CLI reports zero sessions. Immediately
   recheck conditions, verify the exact service path and valid NetEase signature,
   then act. Count attempts before acting; enforce 10-minute cooldown, at most
   2 attempts/hour and 5/day. Persist counters across guard restarts.
5. **Ambiguous hangs.** A running server with failed GUI IPC is reported as
   unknown and is not automatically restarted. CLI device status has not been
   proven to enumerate incoming host sessions. `Recover.bat` is the explicit
   local service-recovery command and can interrupt an incoming connection.
6. **Lifetime.** `Install.bat` requests Windows administrator consent and creates
   one named Task Scheduler task, interactive for the current user at logon.
   It starts now, runs hidden, restarts a failed guard at most 3 times at 1-minute
   intervals, and does not end on battery power. A file lock prevents two workers.
   Before user logon the existing UU Windows service remains responsible for
   host availability; this guard is not a pre-logon service.

Bypassing a third-party proxy does not mean P2P is always possible. UU may need
its own relay because of NAT, UDP filtering, or the controller's network. Keep
UU's relay fallback. No local watchdog can repair a powered-off host, upstream
outage, or vendor outage. A second authenticated access route is a separate
future option; no new remote-access port/account is opened here.

## Controls

Run these BAT files from this directory:

| File | Effect |
| --- | --- |
| `Diagnose.bat` | Read configuration/state, save a local diagnostic snapshot |
| `Apply_HZ_Bypass.bat` | Add missing UU paths; save exact rollback receipt |
| `Install.bat` | Administrator consent; install and start logon guard |
| `Start.bat` | Resume installed guard, clearing its own STOP request |
| `Stop.bat` | Request guard stop; UU itself stays running |
| `Status.bat` | Read the last observation, including age/staleness |
| `Monitor.bat` | Read-only refreshing console; Ctrl+C closes only this display |
| `Recover.bat` | Explicit, confirmed local service restart/start |
| `Remove.bat` | Remove owned scheduled task; keep UU and routing unchanged |
| `Rollback_HZ_Bypass.bat RECEIPT` | Remove only the exact inserted rows |

Direct CLI examples from the project root:

```powershell
python tools/uu-remote-guard/guard.py plan
python tools/uu-remote-guard/guard.py watch --cycles 1
python tools/uu-remote-guard/guard.py rollback-hz-bypass --receipt "C:\exact\hz-change-receipt.json"
```

Python uses only the standard library. No package installation is required.
BAT launchers use the Python on PATH; the scheduled task pins the absolute
interpreter selected at installation. Reinstall the task if that path changes.

## Acceptance

- Unit tests cover recovery refusal, active sessions, network loss, unknown
  status, identity drift, thresholds, clock reversal, durable rate limits,
  idempotent SQLite changes and exact rollback preserving existing apps.
- The real Windows probe, installed UU CLI echo and device status can be tested
  without interrupting UU. One-cycle observation does not prove long-term uptime.
- External installation, HZVPN reload, an actual remote session, and recovery
  after a genuine failure require separate evidence. Do not call local-ready
  status end-to-end connected.
- If Clash is enabled later, HZVPN exclusions do not configure Clash. Use the
  active client's supported per-process DIRECT/exclusion facilities and verify
  that client separately. A plain DIRECT rule in Mihomo still depends on its
  core and rule mode; it is not equivalent to bypassing every VPN.

Primary routing reference:
[Mihomo process rules and rule priority](https://wiki.metacubex.one/config/rules/).
UU CLI semantics above were read from the installed signed binary's `--help`.

## Ownership and handoff

Only `tools/uu-remote-guard/` and its ignored runtime directory belong to this
task. Preserve the research execution owner's `.ops/PROJECT.md` and other dirty
files. This README is this independent utility's design and handoff. The user
explicitly extended the project-only write boundary for the eight HZVPN bypass
entries and the current-user guard task on 2026-10-18. HZVPN reload and an actual
remote session remain separate acceptance steps; see `RESULT_REPORT.md`.
