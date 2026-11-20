# MX original Kaggle preparation and recovery

This department delivery is local preparation, not formal execution admission.
Original scope is C0/C1, 250 updates each, seed 7101, 24 native episodes.
No optimizer update, native episode, cloud allocation or credential export ran.

## Reproducible local commands

From the project root:

```powershell
python -B -m unittest research.mx_kaggle_20261026.test_preparation -v
python -B -m research.mx_kaggle_20261026.recovery inspect --archive reports/mx_kaggle_20261026/MX_MOUNTED007_RECOVERY.tar
python -B -m research.mx_kaggle_20261026.recovery restore --archive reports/mx_kaggle_20261026/MX_MOUNTED007_RECOVERY.tar --destination reports/mx_kaggle_20261026/restored001 --sha256 cdc59e87b3ddcfdd56278e4aeb0ae0b7e917f622c087abd9f5a7c94f7cfd96e6
```

The archive is 17,971,200 bytes, 112 files. It contains precisely the 111
hash-pinned mounted007 members and its original MX_ENVIRONMENT.json. It excludes
credentials, live state and unrelated files by construction. Existing destinations
are refused. Corrupt/partial restoration remains for diagnosis; there is no cleanup.
This is source/environment metadata recovery, **not a trained checkpoint**.
Its plan SHA is `4a7df23fb3e4cfcbd591a5e5fde445173984ff64fb501161c79c53a9fe82f719`.
Its contract SHA is `f6060a1f5ef8c8e87cf36fa34712eb8b056b46e076af1040ef779dcab1cc17dd`.

After root admits a finite preparation task and supplies exact provider mount paths,
the restored original code is executable in the supported Linux CPython 3.13 +
OSMesa runtime. Run from the restored capsule directory:

```sh
python -B -m research.mx_kaggle_20261025.cloud_prepare --packet "$PWD" --plan-sha 4a7df23fb3e4cfcbd591a5e5fde445173984ff64fb501161c79c53a9fe82f719 --work /kaggle/working/mx_preparation001 --mounts-json /kaggle/working/MX_MOUNTS.json --seconds 1800
```

MX_MOUNTS.json requires exactly `training_tree`, `native_archive`, `data_archive`,
`descriptor`, `checkpoint`, `backbone`, all pointing to actual mounted assets.
Reuse private data version `lotus30/doastra-mx-original-training-data-20261025-v1/1`,
environment `lotus30/doastra-original-cp313-environment-20261024-v2/1` and the original
ACT bound v7/1 model/backbone. Resolve actual paths from provider inventory; do not
guess directory names. Original cloud_prepare validates every input before use.
The preparation has STOP support and a bounded owned process group; it does not
run formal science. Its 1800-second preparation limit does not change science scope.

## Private access: actual interfaces and remaining integration

The MX job uses `formal_v1.access_worker.BoundaryAccess` and host
`mx_formal_archive_20261024.access_host.Exchange`. The event sequence is
REQUEST -> candidate/OFFER -> ACTIVE -> CONFIRM -> TERMINAL -> ACCEPTED.
The worker probes through the original Store; the host independently verifies
provider bytes, observes the actual active slot and only then promotes its guard.
The save reserve and next-unit validity remain enforced by the original modules.

DATA192 `WorkerBoundary` / `HostBoundary` use ACCESS_REQUEST, OFFER, ACTIVE,
CONFIRM, SELECTED, READY instead. Their fields and sequence are different;
they cannot be substituted for MX or used as evidence that MX is integrated.

`PrivateContents(remote_root, read_bytes, write_bytes)` adapts a real private
transport to MX's `download(remote, local)` / `upload(local, remote)` ABI. It bounds
JSON size, confines remote paths, rejects master/refresh/client-secret/private-key
material, verifies uploaded bytes and never retries an ambiguous mutation.
The original Exchange still owns credential identity, freshness, provider proof
and promotion. Callbacks must use the exact live provider job's authenticated
private filesystem; a dictionary fixture is only a unit test. Root must also
retain private local ACL enforcement. Neither callback is implemented by this
module and no provider capability is asserted.

The installed Kaggle API inspected locally exposes batch push, kernel output
download, status/logs and dataset versioning. Its `kernels_output` uses
ApiListKernelSessionOutputRequest; it is not the original live Contents upload
API. No authenticated live private bidirectional filesystem implementation was
found in the project Kaggle adapter. This is an audited integration gap, not a
claim that every possible Kaggle service lacks such functionality. A private
dataset or an initial secret supplies bytes but does not prove in-run renewal.

Original ShortAuth reads only access_token/expires_at_epoch/scopes and raises
SHORT_TOKEN_RENEWAL_REQUIRED_BY_LOCAL_CONTROLLER on forced renewal or expiry.
It has no refresh capability. Do not upload master/refresh credentials, publish
candidate files as kernel outputs, replace provider proof with a local receipt,
or shorten the 500-update/24-episode contract to fit one token.

Root's exact next dependency is a real authenticated live private read/write
transport compatible with Exchange, plus actual provider proof/release and
finite scientific supervision. Once available, inject PrivateContents into the
existing Exchange; exercise real closed-boundary promotion without replaying any
consumed scientific qualification. Then use the original scientific_entry.command
with a caller-frozen job config and exact completed preparation. Merely setting
exchange_base is insufficient. No existing Colab owner or frozen source was edited.
