# T0/T1 interface for the current named dispatch

Authority and order: `plans/project_realignment_20261021/CURRENT_DISPATCH.md`.
Public owner maintains this source and resource accounting; original scientific
owners integrate only a new version of their own controller. No active frozen
source is edited by these hooks. Console owner must explicitly report ready
before the public owner starts the one real login process.

## T0 result contract

The actual public result will live in a new, immutable attempt directory under
`drive_transport_20261021/qualification/`. A consumer requires an actual
`T0_PASS` receipt bound to the tested source SHA, not this specification, an
offline fixture, a credential file, the old12-check JSON or a historical mount.

Required fields: schema `doastra.drive.t0.v1`, status `T0_PASS`, timestamp,
source_sha256, login_result, independent_process_refresh_result, probe_receipt,
existing_input_receipt, namespace_manifest_path/sha256 and limitations. Probe
receipt contains exact Drive file_id/parent_id, bytes<=4096, SHA256 and
`PROVIDER_API_FULL_BYTE_SHA256_READBACK`. Existing input receipt contains exact
MyDrive path, unique stable file ID, frozen bytes/SHA and the actual readback
level. Path resolution alone is metadata, not content verification.

The first existing input is
`MyDrive/doastra_round2/mainline_pusht/environment/native_cp313_d9065e6c064cdcee.tar`,
34088960bytes, SHA256
`6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378`.
Read its provider bytes as a bounded hash stream; do not create another local
environment/archive copy. Larger old training assets are resolved locally and
downloaded/restored only on the qualified VM. Fresh-VM restoration is a separate
receipt; the first B1 new stage may supply it before a second CPU is admitted.

## Short task: M1

Before the900second lease, `export-token --line mainline --min-valid-seconds 1020`
requires actual token expiry to cover the entire lease plus120seconds. It
refreshes once if necessary and refuses inadequate actual lifetime. The owner
still verifies the VM private-file publication and fixed lease; token presence
does not qualify the environment or authorize a new VM. No extra renewal
observer is needed for a task fully covered by that token.

## T1 hook for longer tasks and checkpoint backpressure

`controller_access.tick(...)` is an event hook, not a daemon. Call it from the
existing owner controller before each safe work unit and when draining the
existing checkpoint queue. Inputs map to the original contract/ledger:

- exact line and endpoint, original lease_deadline;
- worst-case unit_seconds, frozen closeout_seconds and sync_seconds;
- an immutable pending snapshot `[{'id': generation, 'created_epoch': epoch}]`;
- positive max_unconfirmed and max_lag_seconds;
- existing bounded `publish(path, endpoint=..., deadline_epoch=...)` callback.

The publisher sends only the access-only candidate through the owner's private
file transport, with verified atomic/double-slot publication to the exact path
the VM ShortAuth reads. It returns endpoint, remote_sha256 and
verified_readback=True from an actual readback. This callback and worker-side
publication still need real VM qualification. A false/missing/different-owner
receipt cannot admit work. Refresh credentials/client secrets never reach VM.

Output separates `start_new_work` and `sync_allowed`. A full/old unconfirmed queue
blocks new units while allowing existing work to drain. Renewal or publication
failure blocks both; the original controller applies its existing bounded
salvage/closeout/release policy. The prior credential slot and checkpoint remain
preserved until actual publication confirms the new slot. Token expiry must
cover the next unit/sync plus the renewal margin, never beyond the actual token
lifetime or one hour. Cached publication is reused only for the same endpoint,
exact bytes and sufficient remaining lifetime.

The original controller must bound the auth/publish call and preserve its own
lease/cost watchdog. These functions do not prove local-offline operation,
continuous provider availability, remote self-release, fresh-VM restoration or
complete training recovery. No second observer, scheduler or experiment ledger
is introduced.
