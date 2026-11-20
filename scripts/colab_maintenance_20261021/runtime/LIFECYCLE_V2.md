# Prospective ownership revision: reject preexisting endpoints

Use `lifecycle_v2.py` for a separately frozen new preallocation consumer. The
five public names retain the v1 call ABI: OfficialProvider, allocate_once,
reconcile, release_exact and process_observation. Existing lifecycle.py and
old contracts/tickets/runs are not edited or silently migrated.

This corrects the original B1 local production counterexample in
`reports/branch1_min_train_windows_20261022/OWNERSHIP_COUNTEREXAMPLE.json`:
with a preexisting foreign endpoint, a synthetic assign return for that same
endpoint could pass v1 positive SDK capture checks, write BINDING/alias and later
unassign it. That is a conditional local counterexample, not evidence Google
returned another owner's endpoint.

## Ordering and fields

The original caller still owns the approved shared transaction. Call
`allocate_once` inside that same with-context, covering fresh inventory,
quota/admission, UUID intent, one assignment, full return, binding and alias.
The optional `assert_held=held.assert_held` keyword adds liveness checks; it does
not create a lock or replace public admission. Existing correctly held call
sites can change only their runtime import and source closure.

Before any SDK assignment, V2 obtains an actual successful `provider.endpoints()`
list. Missing/malformed/duplicate inventory or an exception refuses assignment;
it is never an empty list fallback. Failed observation is retained separately
as BEFORE_INVENTORY_FAILED.json, without an INTENT or assignment request.

The exclusive fsynced BEFORE_ENDPOINTS.json contains the named scope, observed
time, sorted endpoint list and negative-exclusion purpose. The frozen core then
persists INTENT.json with its original fresh notebook UUID plus:

- `ownership_revision = REJECT_PREEXISTING_ENDPOINT_V2`
- `before_endpoints`
- `before_inventory_sha256`, the complete original snapshot byte hash

V2 composes the unchanged v1 implementation with a provider guard. The first
operation in core._bind obtains existing_endpoint; V2 rejects membership in the
original before list at that point, before core writes BINDING or touches alias.
The complete returned SDK model is still retained privately before any attempt
to bind. A returned endpoint outside the list is not owned merely because it is
new in inventory: the original exact-UUID SDK response/full-capture proof is
still mandatory. There is no inventory-difference ownership inference.

Reconciliation validates the revision, exact snapshot bytes and scope/list
agreement, then performs only the original UUID GET. A foreign response is
rejected even if binding was requested. A proposal/no endpoint remains UNKNOWN
and does not authorize another POST.

Release explicitly rejects a BINDING endpoint in the immutable before list
before any release request or account IO. The provider's unassign path has the
same negative guard too. This protects against a legacy-shaped or otherwise
incorrect binding already on disk. Original positive capture, UUID, scope and
live same-OS controller checks remain in force. Damaged/missing before evidence
does not authorize release. A v1 INTENT without this revision is not adopted.

## Focused actual local validation

`reports/colab_maintenance_20261021/runtime/LIFECYCLE_V2_VERIFICATION_1792628689348094700.json`
uses real Windows identity, SDK Pydantic models, StateStore, native private ACL,
capture/readback and file fsync. The tests run in the actual original Linux
flock transaction through the qualified bridge, with an isolated test lock;
only the external Client's account methods are in-memory fixtures.

It confirms preexisting return and same-UUID foreign GET produce no binding or
alias; even a locally constructed legacy-shaped foreign binding cannot reach
unassign. Inventory failure makes zero assignment calls. A fresh exact response
binds/releases only its new endpoint while retaining the foreign one, and a lost
return recovers by the same UUID GET without another assign. Damaged snapshot
bytes refuse release. Snapshot fsync precedes INTENT and SDK entry.

Actual cloud requests/VM/model calls are zero. No T1/model qualification or old
cloud attempt was repeated. The existing v1 SHA remains unchanged. E/B1 must
freeze their explicit successor source closure/new public ticket; this report
does not consume the prior dd/925 or change any currently owned R6 instance.
