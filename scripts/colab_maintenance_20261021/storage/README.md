# Storage handoff

Owner S: `01a15f13-f79c-7e02-9bcf-6468db3dc782`. This module owns only
`scripts/colab_maintenance_20261021/storage/` and
`reports/colab_maintenance_20261021/storage/`. Resource tickets, resource index
and heartbeat belong to the original public owner. Public explicitly handed
credential/namespace maintenance to S and stopped those writes until explicit
handback; only the specifically authorized private credential targets are an
exception to S's normal two-directory write scope.
Scientific owners keep their contracts, source, runs and VM controls.

`publish_assets.py` is a small caller of the existing production `Store`. It reads
an exact request, verifies source/namespace/asset bytes, uses `ShortAuth`, binds an
existing namespace and calls `Store.put`. It does not export credentials, refresh,
create a namespace, start a VM, retry a write or activate a worker. An uncertain
transfer leaves the original journal intact and produces a sanitized failure
receipt. Reentry needs reconciliation of that journal and stable generation ID.

Run from the project root in the existing WSL Python (no environment install):

```text
python -B scripts/colab_maintenance_20261021/storage/publish_assets.py \
  --request reports/colab_maintenance_20261021/storage/request-act_time-package.json \
  --short-token EXISTING_PRIVATE_ACCESS_ONLY_PATH \
  --private reports/colab_maintenance_20261021/storage/.private \
  --receipt reports/colab_maintenance_20261021/storage/PROVIDER_act_time-package.json
```

Use `--check-only` without token/private arguments to stop after actual file
initialization at the external provider boundary. Requests use project-relative
paths so Windows and WSL resolve the same bytes. The caller supplies an existing
access-only file; it is never copied into this module. `.private` holds resumable
transfer journals and must remain excluded from Git. Its actual NTFS DACL was
checked as user28389 and SYSTEM FullControl only; DrvFS mode0600 is insufficient
evidence. Caller must repeat permission verification if that directory changes.

`readback_existing.py` accepts the same request/access/private/receipt arguments.
It locks the original stable-ID journal, validates exact metadata and streams
provider bytes, with at most three GET attempts on transient failures. It never
issues POST/PUT or generates another ID. Only verified content permits a local
COMMITTED journal/receipt.404 or identity mismatch preserves the original state.
Actual MX R4 and ACT config were reconciled this way after response/stream
failures; both succeeded on their first GET reconciliation attempt. No claim is
made that the three-attempt retry branch was exercised by those cloud results.
For a large object whose full response repeatedly disconnects,
`--range-readback` uses4MiB GET ranges, checks each exact206 Content-Range and
length, and hashes their concatenation against the frozen whole-object SHA.
Each range gets at most two attempts; failed range bytes are discarded before
updating the whole checksum. No file is published or reuploaded by this option.

The current new namespace transport is
`D/drive_transport_20261021/drive_transport_models_v2.py`, SHA
`442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1`.
Original `drive_transport.py` SHA779 and `controller_access.py` SHA943 remain
unchanged. Original `Drive_Transport.ps1` still calls the original transport;
its line choices exclude the three new lines. Original controller imports that
same old line set and its deadline ABI is not the new uncapped consumer ABI.
New consumers must use the explicitly bound v2 source, with their existing
qualified owner controller; changing a shared import path is not an integration.

All three namespace manifests and provider probes live in
`D/drive_transport_20261021/qualification/model_namespaces_v2/`. Their schema is
`doastra.drive.namespace.v1`; manifest bytes are passed intact, and
`Store.bind_namespace(manifest, line)` checks the provider folder and line.
Namespaces are client conventions, not Google authorization boundaries.

Access-only schema contains exactly `access_token`, `expires_at_epoch`, `scopes`.
Only the designated credential owner exports it through the existing verified
local helper. `ShortAuth` refuses expiry within60seconds or missing scopes. No master
refresh credential/client secret goes into requests, source packages, VM or Git.
Export/upload/readback, worker candidate offer, safe-boundary activation/probe
and controller CONFIRM are separate evidence layers. Asset upload receipts do
not prove any worker is active or any model has run.

The requests bind ACT-TIME package004 and historical checkpoint/config/backbone;
MX's owner superseded R3 with R4 case93abbd50, so the current request is R4. The
4.53GB environment remains a provider reference only and must be restored/full
SHA-checked on the owned VM. Environment Python is supplied by the actual restore
receipt and executable path, never an old VM absolute path. E owns that restore
and cold-package validation. S does not download the environment or run models.

π0 uses the already created pi0 namespace. Legal fixed-revision tokenizer asset
access is separate from Drive authentication and remains tied to the public
owner's live credential check. Do not infer local HF authentication from a user
report of browser approval. No duplicate login, account switch or secret output.
