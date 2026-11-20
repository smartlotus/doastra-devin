# MX private exchange overlay 001

This supersedes the earlier department README's unresolved transport discovery:
ACT-TIME005 now supplies an implemented private Drive mailbox pattern. Its actual
CPU proof is documented at reports/act_time_kaggle_20261026/revision005/LIVE_RESULT.md.
Both real rounds used a still-valid cached short grant: that evidence does not
prove expiry-triggered OAuth refresh, MX operation, or scientific admission.

Direct binding of ACT-TIME DriveContents is unsafe: it fixes `act_time` in the
Store journal, write line and metadata checks. ACT-TIME's Worker/service also
uses a different handshake. This overlay changes only the transport binding:

- `MXDriveContents` retains the original Store.put/DriveAPI full-byte interface,
  using the existing `mx01` namespace `1iR13YCRiZvHKdyEZzdFmTC0pwkWOGKHI`.
- `MailboxBoundaryAccess` subclasses the original MX worker and overrides only
  its filesystem waits. Original request, credential promotion, Store probe,
  confirmations, original timeout/save reserve and scientific boundary remain.
- `HostContents` supplies the original MX Exchange with the actual worker active
  credential under an immutable `private/active_<request_id>.json` object. The
  original mutable active path otherwise collides on the second rotation.
- `installed_worker` is an explicit scoped runtime overlay for the original
  job's internal BoundaryAccess import. It restores the original class on exit,
  rejects nested binding, and changes no frozen file. Root must admit/freeze the
  overlay before scientific use; the context manager is not an admission.

## Root integration entry

Use one owned logical root and launch/boot identity for both sides. Keep all
worker credential/exchange/store state in the existing private `/tmp` tree,
never Kaggle working outputs. Bind original MX namespace on both original Stores
before mailbox use. Do not reuse the ACT private dataset/namespace or its producer.

Worker-side, inside the already-owned job process:

```python
from research.mx_kaggle_20261026.private_exchange001.mailbox import MXDriveContents
from research.mx_kaggle_20261026.private_exchange001.binding import installed_worker
from research.mx_kaggle_20261025.scientific_entry import execute

with installed_worker(lambda store: MXDriveContents(store, logical_base, boot_id)):
    result = execute(preparation, frozen_plan_sha, job_config, frozen_config_sha)
```

This is the existing original scientific entry, not another worker implementation.
The root's finite supervisor must own its invocation, STOP and terminal handling.
The original initial grant must remain valid for the exchange and save reserve.
An expired grant cannot download its own replacement.

Host-side, inside the existing root lifecycle observation loop:

```python
from research.mx_formal_archive_20261024.access_host import Exchange
from research.mx_formal_archive_20261024 import access_producer
from research.mx_kaggle_20261026.private_exchange001.mailbox import MXDriveContents
from research.mx_kaggle_20261026.private_exchange001.binding import HostContents

mailbox = MXDriveContents(original_mx_store, logical_base, boot_id)
contents = HostContents(mailbox, config['remote_active_path'])
exchange = Exchange(project_root, config, contents, access_producer,
                    independent_mx_provider_probe_verifier, original_acl_verifier)
# On the exact owned worker's NEED_ACCESS event (one retained Exchange object):
status = contents.tick(exchange, exact_request_id)
```

Set `remote_exchange_base = logical_base + '/exchange'`,
`remote_private = logical_base + '/private'`, and
`remote_active_path = logical_base + '/private/active.json'` in the original host
config. The worker writes each immutable active slot itself before ACTIVE. Host
Exchange still verifies actual downloaded bytes and independent provider proof
before guard promotion and ACCEPTED. Keep its original MX producer registration
and owner-private mutable working guard; do not mutate the bootstrap or shared
canonical exporter target. The Windows Store can reuse revision005's
windows_store_bridge.windows_transport(), but bind `mx01` with its own manifest.
No additional service, probe, scientific qualification or forced refresh is added.

The host needs the exact event request ID from the owned worker observer; this
overlay does not introduce a watcher, resubmission, scheduler or provider control.
Mailbox mutation ambiguity remains fatal under the original Store journals.
The root must retain journal/guard/event state; this overlay does not make a fresh
Exchange process a safe replay of an interrupted credential event.

## Verification and limits

```powershell
python -B -m unittest research.mx_kaggle_20261026.private_exchange001.test_binding -v
```

Six isolated tests pass, including two complete original MX worker/host rounds,
same active/guard SHA after both rotations, exact immutable active slot selection,
namespace rejection, master-token rejection, full byte metadata/readback ABI,
ambiguous generations and scoped runtime binding restoration. All credentials,
producer exports and provider receipts in tests are explicitly synthetic. No
real credential body, provider, model, native or GPU was read/invoked.

Uncovered: actual MX bootstrap/private-input delivery and fresh grant validity,
root producer registration/ACL/exact provider-owner checks, real MX namespace
mailbox operations, expired-token OAuth refresh, live supervisor integration,
cloud environment/qualification and formal 500 updates/24 episodes. Existing
ACT-TIME006 remains untouched and is not MX validation. No formal budget changed.
