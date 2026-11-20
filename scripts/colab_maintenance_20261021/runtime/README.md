# Runtime seam v1

Opt-in functions for **new** already admitted attempts. No caller is required to
migrate an active/frozen run. The public owner retains resource index, ticket,
account admission and heartbeat; research owners retain scientific dispatch and
their VM. This directory has no launch/stop CLI and starts no observer.

```python
from scripts.colab_maintenance_20261021.runtime.lifecycle import (
    OfficialProvider, allocate_once, reconcile, release_exact, process_observation)
from scripts.colab_maintenance_20261021.runtime.capture import make_capture

provider = OfficialProvider(already_authenticated_client, task_local_session_store)
capture = make_capture(owner_private_response_root)
# scope and admit come from the original owner's current contract/public ticket.
allocation = allocate_once(attempt_directory, scope, provider, capture, admit)
# Interrupted assign/alias: exact original UUID GET, never assign again.
observation = reconcile(attempt_directory, owner_thread, run_id, provider, capture)
# bind=True requires the exact original local controller still alive.
# Save original scientific results first, then release this creation proof only.
release = release_exact(attempt_directory, owner_thread, run_id, provider)
```

`scope` requires nonempty `owner_thread`, `run_id`, `alias`, `contract_sha256`,
`ticket_sha256`; `requested={variant: GPU, accelerator: T4, shape: null}` uses
the installed SDK enum values (shape null/0=standard, 1=high RAM).
`user_time_cap` and `user_CU_cap` must both be the literal `NO_USER_CAP`.
`admit(scope)` must verify the original owner's source/input/public ticket and
current actual account admission; it raises on failure. No admission is implied
by successfully importing this module. Old finite allocation helper's CPU/time
validation is **not** called: only its exclusive fsynced `record/read` is reused.

For a short-lived SDK child, pass `scope.controller` as the persistent guard's
exact **same-OS** identity. Direct calls by that persistent guard can omit it and
use self. Windows controller to WSL child identity bridging is not implemented;
keep the existing original owner's verified bridge instead of passing a Windows
PID to Linux `/proc`. Original-controller loss requires explicit handoff. This
version has no automatic takeover or detached launcher.

`OfficialProvider` receives the client's account OAuth session. It never reads a
credential path or uses the kernel proxy for GET/unassign. Use a private task
session store, as existing clients do. This module does not configure or replace
shared credentials. The caller serializes its original allocation transaction;
exclusive INTENT protects one attempt directory, not two unrelated directories
or accounts. Never make a new directory to replay an ambiguous attempt.

`make_capture` adapts Can's full-model capture and Windows OWNER/SYSTEM DACL or
POSIX 0700/0600 verification to a caller-selected directory; the original Can
helper is fixed to its own private path. Existing verified capture callbacks may
also be passed. They must return an absolute `private_path`, `bytes`, `sha256`,
and `private_protection.verified=true`, after closing/flushing/fsync and readback.
The full `model_dump(mode='json', by_alias=True)` must be present. Raw responses,
proxy URLs/tokens and session files stay private. Public receipts contain only
references and hashes. A capture failure leaves the intent and blocks alias
creation; it does not permit a second assign.

## Immutable identity and recovery

INTENT: owner/run/alias/contract/ticket/request, generated notebook UUID, original
request epoch and controller PID with creation identity (Windows creation epoch;
Linux start ticks plus boot ID). The controller identity is recorded before
SDK entry. `ASSIGN_ENTERED` is fsynced before SDK `assign` can POST. Complete
private return + public hash receipt precede `BINDING`, which precedes alias IO.
Binding records endpoint and original UUID/scope, even if alias IO fails.

SDK VM lease is `NOT_EXPOSED_BY_INSTALLED_SDK`; proxy token expiry is credential
expiry only. No synthetic VM deadline is made from token TTL or old user caps.
Cost samples are observations; a stale sample is not a canceled budget gate.
Actual provider quota/balance and valid credential admission remain caller duties.

Lost response recovery calls `_get_assignment` exactly once with the persisted
UUID and identical requested enum values. No endpoint in the GET means
`ALLOCATION_UNKNOWN_NO_REPLAY`, even if inventory has one unfamiliar CPU.
Read-only reconciliation never binds by default; a changed endpoint conflicts
with an earlier binding. Rebinding needs the original exact controller alive;
transferring controller ownership needs a separate explicit original-owner
handoff and is deliberately not automated here.

Remote worker evidence remains the original owner's production receipt:
owner/run/UUID/endpoint plus remote PID, creation time or start ticks, and Linux
boot ID. VM allocation/kernel activity alone never proves worker liveness.
`process_observation` checks a **local** PID identity; it sends no remote query
and never signals a process. Missing PID means ABSENT; mismatched creation/boot
means IDENTITY_MISMATCH; permission/OS observation failure stays unavailable.

Release requires the immutable BINDING and original complete SDK capture hash
to agree on endpoint, scope and UUID. It sends one account OAuth unassign and
one inventory readback. `RELEASE_CONFIRMED` requires this endpoint's absence;
remaining endpoint or failed observation gives `RELEASE_UNKNOWN`. Every call
has a distinct immutable request/result receipt. Unknown is never zero cost or
automatic authorization to stop another endpoint. No retry loop is installed.
The caller decides a bounded follow-up after inspecting the receipts.

## Existing bindings and package files

Keep already qualified originals in use:

- Mainline: `research/pusht_min_train_20261021/sdk.py`, which already performs
  full capture and same-UUID GET; do not patch its frozen globals for another line.
- B1: `reports/branch1_min_train_adapter_20261021/durable_assignment.py`; its
  new uncapped GPU intent differs from older CPU helper's finite-window contract.
- Can: `extensions/can_r2/reset_publication_allocation_r2.py` and its verified
  `publication_evidence_r2.capture_sdk_response`; preserve frozen reset diagnostic.
- Smol: original cloud controller/guard owns its release. Full remote result
  retrieval failure and VM release are separate evidence fields.
- Retained B1 controller implementation already captures closed child stdout/
  exit and local closeout; do not create a second guard around a running owner.

Clean source packages need this directory's `lifecycle.py`, `capture.py` and
unchanged `scripts/colab_cli_20261020/allocation_intent.py`,
`scripts/colab_cli_20261020/m2_v4/owner_identity.py`. Include their pinned hashes.
Existing WSL official SDK environment is used; no installation is required.
Execution owner owns asset bindings/remote entry/result counters/namespace;
none of those scientific values are copied into runtime constants.

Run the real unpack/IO checks with the existing WSL venv:
`python -B reports/colab_maintenance_20261021/runtime/verify.py`.
See the report's VERIFICATION.json for exact source hashes and covered boundary.
These checks use synthetic HTTP and no real VM; they cannot establish provider
allocation/release, cloud self-release, full training recovery or Linux/Windows
shutdown survival. Filesystem fsync is tested; host power-loss durability is not.
