# Executable integration continuation

Use the latest packet named in reports/mx_kaggle_20261026/private_exchange001/EXECUTION_VALIDATION.json.
Earlier packet002–009 are local-only development artifacts, never submitted.
The current source packet contains the unchanged mounted007 closure, the five
cloud overlay modules, the original Drive transport and exact MX namespace JSON.
HostSession and the original MX producer remain host-only. No credential body is
in the archive. Root still owns submission, bootstrap delivery, observer and release.

`entry.execute` now performs the actual sequence: original bounded cloud_prepare
-> stage hash-pinned overlay -> project the exact access-only bootstrap into its
private mutable slot -> generate deterministic original job/runtime config ->
supervise the prepared venv -> original scientific_entry -> original job/prefix,
training and native evaluation -> closed final archive -> original ordered-shard
Drive publisher. No replacement training loop, scientific probe or new service.

`runtime.supervise` reuses original close_child/linux_identity, a finite root wall
window, original safe-boundary grace, retained PID/start-time/boot identity and a
post-closeout live-session check. STOP is delivered before grace; the worker has
its own remaining deadline so losing the parent cannot make it unbounded. A live
descendant or ambiguous closeout prevents final archiving. Root must still stop
and confirm provider termination. A hard stop can leave incomplete/UNKNOWN work;
the code does not claim every interruption is cleanly resumable.

The final archive excludes run/private. Only sanitized request IDs and terminal
metadata go to public stdout; full child log and credential/store journals remain
under /tmp. Request notices are relayed only **after mailbox REQUEST upload**.
Relaying NEED_ACCESS state earlier is incorrect: the original Exchange treats a
missing first request as failure. The safe log relay now handles partial lines and
deduplicates IDs. Original final parts/probe receipts remain provider-dependent.

## Root commands

Local source verification:

```powershell
python -B -m unittest research.mx_kaggle_20261026.private_exchange001.test_binding research.mx_kaggle_20261026.private_exchange001.test_runtime -v
```

Freeze a real SETTINGS.json from SETTINGS_TEMPLATE.json and a six-path MOUNTS.json
using original safety/storage measurements, exact private inputs and actual
provider job identity. Nulls are intentional unknowns, not defaults. The runtime
window controls the deployment, not the original 500 updates/24 episodes.
Do not invent profile measurements or reduce science to fit a short token.
The provider window must cover preparation + runtime + 60 seconds startup reserve.
Bootstrap must remain valid after preparation; the entry validates it again before
any formal work. No refresh/master credential is accepted on the VM.
Before setup it also reads only the exact root-bound short grant and requires
`remaining >= preparation_seconds + max(initial_validity, save_reserve + 60) + 15`.
Insufficient remaining time rejects setup entirely. Original setup's owned process
group remains bounded, and read-only phase observation emits START,
REBUILD_TRAINING, JOINT_ENVIRONMENT, STAGE_DATA and READ_ORIGINAL_INPUTS. After setup
both supervisor/publication and worker run in the restored venv.

After root uploads this credential-free source packet and binds the private input
versions through the existing single provider lifecycle, its one Kaggle entry is:

```sh
python -B -m research.mx_kaggle_20261026.private_exchange001.entry \
  --source "$SOURCE_ROOT" --manifest-sha256 "$PACKET_MANIFEST_SHA" \
  --settings "$SETTINGS" --settings-sha256 "$SETTINGS_SHA" \
  --mounts "$MOUNTS" --mounts-sha256 "$MOUNTS_SHA"
```

Run from SOURCE_ROOT (or set PYTHONPATH to it). These are root-frozen public path/
hash parameters, never secret values. This entry is fresh-only and refuses an
existing run/control/config. Do not rerun it after timeout or ambiguous submission.
The original mounted007 data/environment checks and same-runtime prefix remain.
The Kaggle API submit/release command remains the existing root lifecycle;
this department has not created an alternative provider writer.

Root host integration, one retained object in its existing finite observer:

```python
from research.mx_kaggle_20261026.private_exchange001.host import HostSession
host = HostSession(project_root, frozen_host_config, frozen_host_config_sha)
# From the exact submitted kernel/version's verified stdout stream:
status = host.observe_line(line)
# While the event is pending, continue on the existing bounded observer:
status = host.tick(exact_pending_request_id)
```

The host config is the original Exchange config (`endpoint`, `contract_sha256`,
`host_private`, `guard_active_path`, `registration_path`, `route_mode`,
`save_reserve_seconds`, `next_unit_validity_seconds`, `remote_exchange_base`,
`remote_private`, `remote_active_path`) plus `namespace_path`, `logical_base`,
`boot_id`. The roots/endpoint/profile must equal SETTINGS/JOB. Use an independent
protected working grant under the original MX ACL tree; bootstrap and canonical
producer target remain separate. HostSession uses the original MX producer,
original Windows Store bridge and independent provider metadata/full-byte probe
verification. It adds no refresh loop or alternate credential service.

## Minimal actual acceptance

Do not repeat ACT-TIME005 or create another probe VM. On the original owned MX
run, observe its ordinary closed-boundary exchange: original REQUEST/OFFER,
actual worker slot/provider probe, host full-byte verification, CONFIRM/TERMINAL,
guard promotion and ACCEPTED. This is continuation of the original job's required
protocol, not additional scientific qualification. If no renewal is needed while
the initial grant remains valid, record that fact; do not force refresh and claim
longevity. Preserve all request/receipt identities and the root's exact source/
kernel/version record. After child closure, validate real final-shard receipts,
confirm exact provider termination and perform original independent post-release
readback before scientific acceptance. The supervisor's final status explicitly
requires root acceptance and does not itself mean the 500/24 work succeeded.

## Remaining evidence gaps

Local tests/imports do not prove actual Linux process teardown, GPU compatibility,
native prefix, real MX bootstrap/namespace exchange or expiry-triggered refresh.
This continuation made no provider call and read no real credential body.
Root still needs the original measured safety/storage profile and actual resource
identity; SETTINGS_TEMPLATE deliberately exposes those unbound prerequisites.
No original failure, UNKNOWN, budget, Colab source, ACT-TIME006 or shared entry was
changed. The fresh-only entry does not offer automatic restoration of a failed
scientific run or interrupted host exchange.

Runtime-profile basis: the frozen source gives 2 arms x250 updates, checkpoint
boundaries every25 updates (20 total), 24 native episode boundaries, initial
prefix/arm/evaluation boundaries and final shard boundaries. These counts justify
where to measure and reserve, not invented durations. This department has no
actual MX Kaggle measurements establishing per25-update time, native episode cap,
checkpoint/Drive readback duration or aggregate500/24 wall time. Root should bind
the safety profile from original valid measurements or explicitly record it
unavailable, and choose a finite provider deployment window from actual admission.
Do not copy ACT's old12h setup window or B1 throughput as an MX measurement.
