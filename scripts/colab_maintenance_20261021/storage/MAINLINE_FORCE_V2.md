# Mainline-only force refresh and autonomous caller contract

Module: `mainline_access_v2.py`; function:

```python
from scripts.colab_maintenance_20261021.storage.mainline_access_v2 import export_mainline
receipt = export_mainline(
    audit_path=NEW_PRIVATE_EVENT_AUDIT,
    minimum=REQUIRED_ACTUAL_VALIDITY,
    force_refresh=True,
)
```

Production accepts no alternate master, target, account, scope or HTTP session.
The exact source is the existing local Drive master and the target is the
existing mainline canonical bootstrap access. `force_refresh=True` requires one
real OAuth refresh request even if cache is valid. READY also requires HTTP
success, actual expiry, atomic full local access readback and the existing
metadata GET. Cache mode never labels itself forced. OAuth retries cannot emit a
second POST. Force plus cached-only is refused before any network operation.

This module is standalone/versioned and leaves the old exporter and frozen T1
helper untouched. Bind its exact source SHA and the existing frozen Drive reader
SHA in the new mainline source closure. The caller creates its protected local
audit parent and chooses one immutable event name per actual requested refresh.
An exclusive event intent is fsynced before the operation. Existing audit/intent
or a response-unknown event must be reconciled, not blindly forced again.

An already authorized original mainline controller may invoke this S-owned
writer implementation at its existing safe-boundary renewal events. It uses
the same original `auth.lock` with exclusive Windows handle as S's other local
maintenance writers: serialized calls, not a second independent master writer.
Keep master/refresh/client secrets at their original private path. No master is
copied to a VM; only the access-only result is published. Lock busy has no OAuth
POST and does not justify deleting a lock, launching another controller or
requesting new consent. The existing controller retains finite operation time,
backpressure, STOP, exact endpoint, publication and failure/save/release policy.
No chat wakeup, service, daemon, scheduler or new authentication system is added.

For qualification, require `status=MAINLINE_ACCESS_V2_READY`,
`force_refresh_requested=True`, `OAuth_refresh_POSTs=1` and the successful
refresh HTTP status. Then create a protected immutable access slot with exact
bytes/SHA/expiry and retain the original VM slot-readback, VM selection, provider
probe and controller CONFIRM sequence. This producer deliberately reports all
four VM/publication phases false. A local token refresh/metadata read cannot
replace them. Forced-refresh qualification is not established by a conditional
cache export or by this local HTTP test delivery.

If refresh succeeded but metadata GET fails, NOT_CONFIRMED retains HTTP status,
local access path/SHA/expiry and master-write facts. Do not force again to hide
that read failure. Preserve the original event/private error and use the caller's
explicit read-only reconciliation path. Raw errors stay private; public receipts
contain only type/status/size/SHA and allowed OAuth error enums, never token or
authorization URLs. No fallback login or account switch is called.

`test_mainline_access_v2.py` uses actual private fixture JSON, real shared Windows
file-lock exclusion and a short-lived localhost HTTP stub with strictly fake
credential material. Its six cases cover valid-cache force, ordinary cached
mode, conflicting modes, lock contention, provider retry exclusion and metadata
failure evidence. Tests make0real Google refresh and0VM calls. This is code/HTTP
boundary validation only; a future real mainline qualification retains its own
original scientific/execution identity and evidence.
