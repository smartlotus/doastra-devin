# Smol Base0/250 host credential producer

```python
from scripts.colab_maintenance_20261021.storage.smolvla_access_v1 import export_smol

receipt = export_smol(
    new_private_event_audit,
    request_id="qualification_renewal",
    event_kind="qualify",
    minimum=required_actual_validity_seconds,
    force_refresh=True,
)
```

This is the final E-requested ABI. The earlier proposed `scope_id` and
`execution_contract_sha256` keyword arguments are not function parameters.
The original controller must register the scope, frozen contract/source hashes,
endpoint, request ID, audit path, previous-slot SHA, actual request deadline and
closed-boundary proof before invocation. The producer grants no run and does not
verify the 250-update/126-validation/24-paired scientific contract itself.

Production fixes the existing Drive master
`.runtime/drive_transport_20261021/private/token.json`, its existing exclusive
native Windows `auth.lock`, canonical
`.runtime/drive_transport_20261021/private/short/access-smolvla.json`, and existing
Smol folder `1HepwMKKpcJk7-xKoxdQ-q1o9Rie0Hpvv` with `doastra_line=smolvla`.
It accepts no alternate target, account, grant, HTTP session or namespace.
It never reads SDK credentials, starts a VM, publishes a candidate or logs in.

READY is exactly `SMOL_ACCESS_V1_READY`, with `access_path`, `access_sha256`,
`access_bytes`, actual `expires_at_epoch`/`provider_expiry_epoch`, local full
readback and the existing Smol namespace GET. For forced qualification require
`force_refresh_requested=True`, `OAuth_refresh_POSTs=1` and
`OAuth_refresh_HTTP_status=200`. Normal cache use does not claim force.

Kinds are `initial`, `qualify`, `renew`, `checkpoint`, `episode`, `save`. Force
is accepted only for `qualify`. `minimum` is explicit and finite, 120..3500 seconds;
compute it from the next closed-unit operation and persistence reserve instead
of copying B1's margin. Optional `cached_only=True` refuses insufficient cache
without a POST and conflicts with force. Sufficient cache is reused; otherwise
the original grant refreshes once. No artificial expiry, user time/CU cap or VM
lease is created. The producer's HTTP `(5,20)` limits are technical operation
bounds; the enclosing controller retains its finite request deadline.

Exclusive event intent precedes any refresh. An existing intent or audit refuses
replay and is not overwritten. Unknown/sent POST events must be reconciled, not
renamed and retried. A proven zero-POST lock rejection may be handled as a bounded
local attempt under the original controller. Provider library retries cannot send
a second POST. `NOT_CONFIRMED` retains known HTTP status, actual expiry, master
save and canonical access readback facts; raw errors stay private. Do not force
again to hide a metadata GET failure after a successful refresh.

E owns only the new `reports/smolvla_base250_20261022_v3` consumer revision; old
v2 binding and failed-run records stay intact. Reuse its existing controller loop
and original R2 event identities, with a Smol-specific namespace/client mapping.
At the declared boundary (e.g. every 50 completed updates or a closed episode),
finish and confirm durable writes before requesting credentials. Freeze exact
producer and ACL helper hashes in the final host source closure.

The original consumer must enforce candidate fsync/hash/ACL, owned Contents
upload and full readback, worker private slot promotion at a closed boundary,
the same currently used ShortAuth/storage client's Smol-namespace full-SHA probe,
host independent probe and active-slot readback, matching CONFIRM, worker terminal,
then atomic host guard active-file update and its existing remote LEASE protocol.
Unconfirmed generation blocks the next work unit. Preserve old slot/UNKNOWN and
stop/save/release behavior; never replay an unknown OAuth/probe/scientific unit.
The producer reports all four VM/publication fields false.

For the S canonical precondition use the separate read-only helper:

```python
from scripts.colab_maintenance_20261021.storage.smolvla_exact_acl import verify_smol_canonical
acl_proof = verify_smol_canonical()
```

It fixes only `access-smolvla.json` and its direct protected parent, runs the
existing bundled PowerShell Get-Acl, verifies only user/SYSTEM FullControl, and
returns safe SDDL hashes. It reads no contents/siblings and writes no ACL. Do not
use recursive `capture.protect(canonical.parent, verify=True)` on shared `short/`.
Keep protection of the consumer's own private event directory on its original
supported path. A failed exact ACL check raises OSError and admits no offer.

Thirteen producer tests use fake grants, local HTTP and real Windows locks; five
ACL tests use only dummy private files, plus a read-only actual Smol ACL check.
These tests perform zero real refresh/VM calls and no production ACL writes.
They qualify no Smol cloud T1, optimizer, validation or episode result.

No new initial generation is created during this preparation. After final v3
binding and actual readiness arrive, S can issue the requested initial access
under its existing writer ownership. Refresh/client secrets remain host-only;
the VM receives exactly `access_token`, `expires_at_epoch`, `scopes`.
