# Windows retained guard v1

Opt-in dependency for E-WIN-B1-CONSUMER-01. The existing lifecycle, account
binding, B1 frozen scientific sources and existing runs are unchanged.

Call `supervise(run, controller_command, closeout_command, cwd, **options)` from
a persistent Windows process, or create a JSON spec with those named arguments
and call `launch(spec_path)`. `launch` returns the detached guard's exact Windows
PID and creation epoch; the calling launcher may exit. Commands are argv lists,
never shell strings. All output paths and cwd must resolve within this project.
`closeout_command` may be null for a local-only use.

Optional settings:

- `credential_path`: original owner's actual Drive status/access JSON path.
  `credential_expiry_field` is `expires_at_epoch` by default, or explicitly
  `actual_drive_access_expiry_epoch` for a status-only receipt.
- `stop_path`: defaults to this exact run's STOP. No global/name-based STOP scan.
- `safety_reserve_seconds`: 300; `stop_grace_seconds`: 10.
- `closeout_timeout_seconds`: 120 for the closeout operation only.
- `poll_seconds`: 0.25. There is no overall wall/CU/day limit in this guard.

`run/guard` uses native private directory ACL protection. Its immutable
`OWNER.json` is the guard's raw `{pid, creation_epoch}`. The child is launched
with redirected file stdout/stderr from its first instruction; its creation
time is obtained from the retained Windows process handle, including early
exit cases. `CONTROLLER_STARTED.json` records the guard and child identities.

The original consumer must wait for CONTROLLER_STARTED and verify that its own
creation identity matches child, with guard still live, **before any paid API**.
It must explicitly put the guard's OWNER identity into `scope.controller` for
L `allocate_once`. The same guard remains live through the controller and the
new closeout process, so the immutable lifecycle `_live` check can pass during
closeout after controller failure. Defaulting allocation ownership to a short
controller that has exited would prevent that separate release process.

STOP or the actual credential field entering the safety reserve first creates
`guard/GUARD_STOP_REQUEST.json`. The original controller should observe that
request and perform its existing safe save/closeout. After the finite grace,
an unresponsive child is terminated only if both the retained handle creation
identity and the live Windows PID/creation observation match. No `/proc`,
SIGALRM, `killpg`, global process search or descendant tree control is used.
Unreadable credential observations are logged as unavailable and do not infer
worker failure. Actual valid credentials remain the consumer's admission duty;
this guard is not a substitute for that check.

After child exit the guard closes/flushed/fsyncs the controller log and records
`CONTROLLER_EXIT.json` with actual return code and log hash. Only then does it
invoke the exact closeout argv. `CLOSEOUT_STARTED/EXIT.json` separately record
its retained child, return code, closed output and operation timeout. A locally
successful closeout **does not** prove provider release. The original closeout
must validate the original UUID/endpoint and write the actual cloud receipt.

Duplicate launch/supervision markers refuse a second child. If a live child
cannot be confirmed/terminated safely, FINAL records
LOCAL_CHILD_EXIT_UNCONFIRMED_NO_CLOSEOUT; the guard does not race another local
controller. A guard itself being killed has no outside observer here. Recovery
after guard loss, Windows shutdown/logout, Codex app job-object termination,
remote save/release, and descendant-tree cleanup are not qualified.

Actual local evidence is
`reports/colab_maintenance_20261021/runtime/WINDOWS_GUARD_V1_VERIFICATION_1792625345726075500.json`.
It covers real Windows parent exit while detached guard/controller remain alive,
natural closed exit, scoped STOP, a synthetic expiry field, child exit 3 versus
closeout exit 7, wrong claimed creation-time refusal, and duplicate rejection.
No network, real credential, VM, scientific worker or model was used.

This module supplies no shared allocation mutex. Public must provide the exact
first transaction arrangement. In particular, Windows `msvcrt` locking is not
evidence of interoperability with the existing Linux `fcntl` allocation lock.
