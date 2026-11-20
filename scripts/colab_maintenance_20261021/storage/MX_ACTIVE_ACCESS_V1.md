# MX formal active-access producer

The S-owned `mx01_access_v1.py` is a local producer, with no observer, registry
database, login, VM operation or consumer activation. It fixes the original Drive
master and exclusive Windows `auth.lock`, and writes only the existing canonical
`.runtime/drive_transport_20261021/private/short/access-mx01.json`.

```python
prepared = validate_registration(registration, require_bound=False)
# UNBOUND is valid preparation. prepared['ready'] is False, not launch permission.

receipt = export_mx01(
    new_private_event_audit,
    registration=registration,
    boundary=boundary,
    request_id="checkpoint_010",
    event_kind="checkpoint",
    minimum=required_actual_seconds,
    force_refresh=False,
)
```

`validate_registration(registration, require_bound=True)` and the exporter refuse
an UNBOUND declaration before reading any grant. Required registration fields:

| Field | Binding |
| --- | --- |
| `scope_id` | Frozen scope identifier, e.g. `MX-FORMAL-V1` |
| `line` | `mx01` |
| `owner_thread` | `01a15f00-70bc-78e2-a595-8e064a81be57` |
| `namespace_parent_id` | `1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI` |
| `namespace_manifest_sha256` | `3de1de9909cca643edeca465fa02e1981ee270b43da488d0cbac7ec50fec9c53` |
| `producer_sha256` | Exact frozen `mx01_access_v1.py` bytes |
| `binding_state` | `UNBOUND` for preparation, `BOUND` for export |
| `execution_contract_sha256` | Actual frozen execution contract; null while absent |
| `data_manifest_sha256` | Actual frozen data manifest; null while absent |
| `model_manifest_sha256` | Actual frozen model manifest; null while absent |
| `owner_private_active_path` | Project-relative `.runtime/mx.../private.../` file, distinct from the S canonical |

This checks the caller's frozen declaration and source/namespace identities. It
does not inspect data/model bodies, validate scientific admissibility, or authorize
500 updates or 24 episodes. The original owner verifies the referenced artifacts.
Do not fill missing hashes with placeholders to pass BOUND.

The `boundary` declaration requires `unit_open=False`, `pending_objects=0` as an
integer, `scientific_write_inflight=False`, a nonempty `unit_id`, and a 64-hex
`previous_slot_sha256`. It is the original worker's boundary assertion, not a
producer observation of that worker. The consumer must bind it to the precise
request, endpoint, contract and phase deadline before calling. No outstanding
checkpoint publication or episode may be hidden by setting these fields.

Event kinds are `initial`, `qualify`, `checkpoint`, `episode`, and `save`. Only
`qualify` accepts `force_refresh=True`. Ordinary closed-unit events reuse valid
cache; insufficient actual validity permits one refresh request. Optional
`cached_only=True` refuses insufficient cache and conflicts with force. The
explicit `minimum` must be finite, 120..3500 seconds, derived from the next unit's
execution plus persistence reserve. No B1-specific 1290-second margin is imposed.

READY is `MX01_ACCESS_V1_READY`, with exact canonical access path/bytes/SHA,
actual provider expiry and full local readback, plus a GET validating the existing
MX namespace. Forced qualification additionally needs force requested, one POST
and HTTP200. The same master lock serializes S-owned implementations; the caller
must already own the authorized MX scope. It cannot select B1/mainline targets or
alternate grants/sessions. The original master and Colab SDK remain host-only;
VM access has exactly `access_token`, `expires_at_epoch`, and `scopes`.

An exclusive fsynced audit intent precedes refresh. Existing audit/intent refuses
replay; unknown POSTs are reconciled without renaming the same event. Proven
zero-POST lock rejection can be handled as a separate bounded local attempt.
At most one POST is allowed, including provider-library retry attempts. Actual
expiry is never extended; HTTP status and master/access save facts survive later
failure. Raw errors remain private. Request connect/read timeouts are `(5,20)`;
the original consumer clips the enclosing operation to its phase deadline.

The consumer remains owned by MX and must complete the following in its existing
host/worker loop, not the old 8-optimizer finite adapter:

1. Finish and durably confirm the current checkpoint or episode, with no pending
   write; verify exact endpoint/contract/request/previous-slot identity and STOP.
2. Export, then copy canonical bytes to a new private immutable candidate only
   after matching the producer receipt's SHA, length and remaining validity.
   Verify owner/SYSTEM ACLs on the exact MX file and protected parent. Do not use
   recursive `capture.protect` on shared `short/`, or the B1-only ACL helper.
3. Upload the candidate through the existing owned Contents session and fully
   read it back. Publish the offer bound to the immutable candidate, event,
   previous slot and actual expiry; an upload receipt is not worker activation.
4. At the closed worker boundary, preserve old slot bytes, verify candidate and
   request, then atomically promote the private slot. Reuse the same original
   ShortAuth/client for a new MX-namespace probe with provider full-SHA readback.
5. Download ACTIVE and the actual active slot; check full bytes/SHA and precise
   request/endpoint/namespace. Send the matching controller CONFIRM, then require
   the worker's matching terminal. Independently verify the referenced probe.
6. Only then atomically update the host guard's private active file, verify its
   new SHA, and admit the next work unit. The S canonical is not the guard file.

Failures preserve old evidence and slot/UNKNOWN semantics, stop new units, and
save/release under the original contract. Do not replay an unknown refresh,
publication, probe or OPEN unit. Safe checkpoint/episode stop and actual VM
release are separate from access generation. A provider lease is populated only
from an actual exposed provider field; otherwise it is null. Credential expiry,
request deadlines and local watchdogs are not VM leases or user time/CU caps.

The 15 fake-grant/localhost/Windows-lock tests cover producer behavior plus
UNBOUND/open-unit/pending-write rejection. They perform zero Google/VM operations.
No MX active consumer, full workflow or formal training is qualified by this
delivery. Existing B1 and mainline producers and their frozen evidence are intact.
