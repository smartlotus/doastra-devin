# Opt-in Windows account Client binding

This new file/module pair leaves the frozen `lifecycle.py` and existing consumer
sources unchanged. It supplies one bounded account HTTP binding, not a new
controller, network service or cross-OS dispatcher.

```python
from scripts.colab_maintenance_20261021.runtime.windows_account_v1 import (
    make_client, readonly_snapshot)

client = make_client(existing_owner_selected_private_token_path)
try:
    account_observation = readonly_snapshot(client)
finally:
    client.session.close()
```

The caller runs under the existing Windows Python. Windows native requests,
pydantic, filelock and Google Auth load first, then the installed pure official
SDK directory is appended. The SDK client path and SHA are checked; an unrelated
already-imported SDK is refused. Existing credentials are parsed in memory;
there is no interactive login, config/store mutation or credential writeback.
Only the original owner selects a private credential source. Do not print or
archive its contents.

Default HTTP permits bounded official account GET routes only; control POST is
blocked before HTTP. Local fixtures pass `http_session=...` and
`allow_post=True` to exercise the actual official SDK and unchanged L production
primitives. A future admitted original-owner consumer may explicitly configure
control POST, but this switch is not authorization, a public resource ticket,
or actual provider POST acceptance. No CLI in this module performs control.
The SDK's account OAuth unassign is separate from the runtime proxy credential.

## Evidence

The prior actual Windows official Client observation is pinned in
`reports/colab_maintenance_20261021/runtime/NETWORK_PROBE_1792622420016211000.json`:
inventory 0, balance 192.78701684262612 CU, rate 0 CU/hour. No new live account
request was made for this module. That live observation used the same installed
Client and Credentials/AuthorizedSession construction; this module adds the
route/POST guard and source check.

The new actual Windows local production-path qualification is
`WINDOWS_ACCOUNT_V1_VERIFICATION_1792622695945874400.json` in that report directory.
It uses real official Client/StateStore, native private directory ACL checks,
file writes/fsync/readback and the unchanged `allocate_once`, `reconcile`,
`release_exact`. Only HTTP responses are substituted; no real credential is
read by this verification.

- Exact persisted notebook UUID matches the SDK's query before the only POST.
- Complete private SDK return and binding are fsynced before alias storage.
- Lost POST return recovers via one GET of that UUID, without replaying POST.
- Actual alias file IO failure leaves the binding proof available.
- Wrong owner and substituted endpoint are rejected before account HTTP.
- Release timeout remains UNKNOWN; confirmed absence is separately recorded.
- Default transport refuses a control POST without reaching the HTTP stub.

All three allocation fixture cases have one synthetic allocation POST and zero
duplicate POST. Actual cloud requests/VM/model operations for this qualification
are 0. Earlier local receipts are retained; the final fixture adds an explicit
persisted-UUID-to-SDK-query equality assertion. No frozen L source was changed.

## E integration boundary and exact missing capabilities

E's current `Launch_Case.ps1` starts its persistent Linux controller directly in
WSL. Its scope omits a Windows controller identity, so L records Linux self
startticks/boot. This is a valid same-OS path; this binding does not change it.

The binding is Windows-only and cannot repair network operations by importing
it into a Linux controller. The current `execution/controller.py:sdk_state`
explicitly requires Linux, and the shared public `allocation_transaction.py`
explicitly requires Linux `fcntl`. The existing Windows SDK StateStore works in
the local check; `colab_cli.runtime.ColabRuntime` imports, but no WebSocket,
kernel, execution or remote contents operation is exercised.

A new consumer that keeps a Linux control owner while moving network IO to a
Windows process must explicitly retain that same original-owner admission and
short shared Linux allocation transaction. It needs a narrowly specified
private response/file boundary and exact controller identity; passing a Linux
PID to Windows creation-time checks or a Windows PID to Linux `/proc` is invalid.
Those bindings belong in E's new version and must not alter an active/frozen
attempt. L has not introduced a generic cross-OS RPC service or new lock.

These concrete parts remain missing from this delivery:

1. Actual account assign/unassign POST and exact provider readback on Windows.
   Only the installed API call path and identity checks were run with HTTP stub.
2. An original-owner consumer binding the shared allocation transaction and
   persistent controller across the chosen OS/process boundary.
3. Actual `ContentsClient` upload/download and private access readback through
   the runtime proxy; the account GET uses a different endpoint/auth boundary.
4. Actual ColabRuntime WebSocket execute/result observation on Windows.
5. Complete provider save/full SHA readback and post-release independent readback
   in that consumer; these remain the existing storage/scientific owners' APIs.

Therefore an account GET PASS does not admit a new VM or establish complete
save/release. E was given this exact module and gaps, with research owners
retaining run/VM control. An unsupported network route must not trigger another
new attempt of an old UNKNOWN scientific unit.

The existing Windows requests stack emitted its dependency-version warning
during the import/stub check. No packages were upgraded; successful import and
the prior live GET are not a new full-environment qualification.
