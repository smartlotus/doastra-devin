# B1-only Windows credential producer

```python
from scripts.colab_maintenance_20261021.storage.b1_access_v2 import export_b1

receipt = export_b1(
    audit_path=NEW_PROTECTED_EVENT_AUDIT,
    request_id="qualification_renewal",
    event_kind="qualify",
    minimum=1290,
    force_refresh=True,
)
```

The B1 owner must first bind the request ID, kind and immutable audit path to its
new frozen scope and exact endpoint. The producer does not register or authorize
a run. `event_kind` accepts `initial`, `qualify`, `renew` and `save`; explicit
force is permitted only for `qualify`. Normal events use `force_refresh=False`:
they reuse sufficient cached validity or refresh once when necessary. The
optional `cached_only=True` refuses insufficient cache without a POST and cannot
be combined with force. The minimum is a finite number from 120 to 3500 seconds.

Production fixes the existing original Drive master at
`.runtime/drive_transport_20261021/private/token.json`, its same exclusive native
Windows `auth.lock`, and B1 canonical target
`.runtime/drive_transport_20261021/private/short/access-b1.json`. It accepts no
alternate source, target, account, scope or HTTP session. It reads no Colab SDK
credential. The caller verifies the existing protected user/SYSTEM directory
ACLs before calling, and checks the access file ACL afterwards. Existing Windows
user routing is bound per session; global settings and login are untouched.

The function returns safe metadata, never the token. READY is
`status=B1_ACCESS_V2_READY`, with exact access path/bytes/SHA, actual provider
expiry, local full readback and a GET of the existing B1 namespace. For a forced
qualification additionally require `force_refresh_requested=True`,
`OAuth_refresh_POSTs=1`, `OAuth_refresh_HTTP_status=200`. An ordinary cached READY
never counts as a forced refresh. SDK-parsed provider expiry is retained exactly;
the function does not invent a later expiry, VM lease or project time/CU cap.

Each event claims an exclusive fsynced `.intent` under the shared master lock
before refreshing. Existing audit or intent is refused without replay or
overwrite. There is at most one refresh POST per invocation, including provider
library retry attempts. A lock rejection has zero POSTs; only such a proven
zero-POST rejection permits the caller to register another local attempt for the
same event. A sent/unknown POST, provider error or existing unresolved intent must
be reconciled, not retried under a new audit name. HTTP requests have `(5,20)`
connect/read limits; B1 retains its enclosing finite request deadline and safe
save/stop behavior. These are operation bounds, not cloud duration limits.

`NOT_CONFIRMED` retains known HTTP status, POST count, actual expiry, master-write
and access-readback facts. After a successful refresh the same master is saved;
insufficient actual lifetime then leaves the existing canonical access untouched.
If the subsequent namespace GET fails, the newly written canonical access path,
SHA and expiry remain recorded, but READY is not claimed. Do not force again to
hide that read failure. Raw exception output remains private; public audit uses
error types, safe OAuth enums and hashes. No browser or SDK login fallback exists.

B1 consumes a successful canonical result by copying its exact bytes to a new
protected immutable candidate, verifying audit SHA and actual remaining validity,
then running its existing R2 offer -> full VM candidate readback -> same ShortAuth
activation/provider full-SHA probe -> active-slot readback -> controller CONFIRM
sequence. No new root is admitted before the original worker's ACTIVE_CONFIRMED.
The producer sets all four VM/publication fields false. It does not implement
Contents upload, slot selection, probe, CONFIRM, allocation or collection.

The 12 local tests use fake credentials, real Windows lock exclusion and a local
HTTP server. Their private fixture seam rejects a supplied session with the real
master, and requires exact fake grant values under an S-private fixture directory.
They cover valid-cache force, normal cache, required refresh, exact provider
expiry, insufficient lifetime/cache, conflicting modes, nonqualification force,
lock contention, unresolved intent, provider retry/scope refusal and preservation
of post-refresh metadata failures. They make zero Google and zero VM calls.
These tests do not qualify the new B1 Windows/R2 chain in the cloud.

The frozen `windows_access_export.py` and mainline producer are unchanged.
