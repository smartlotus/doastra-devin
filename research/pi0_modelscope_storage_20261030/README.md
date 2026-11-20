# ModelScope durable provider revision (prepared, not connected)

Owner: this conversation's Pi0 ModelScope/AMD line. This directory is the only place it writes
for this component, and nothing here runs on the instance.

## Why it exists

The formal Pi0 line refuses any checkpoint whose persistence tier is not
`PROVIDER_API_FULL_BYTE_SHA256_READBACK` (`research/pi0_min_train_20261021/storage.py:33-37`).
The only transport it can load is the frozen Drive-era module, whose namespace parent is a Google
Drive folder. Measured on the AMD instance: `www.googleapis.com:443` is `Network is unreachable`;
measured on this box without the tunnel: Drive TCP times out. So the durable provider is what
blocks the remaining plans, not compute.

`bind_storage.py` and `storage.py` are both inside the 78 pinned `sources` of the qualification
binding, so they cannot be edited in place without invalidating the qualification that was just
earned. That makes this a new revision rather than a patch.

## What is here

- `bind_storage_r2.py` - stages `drive_transport.py`, `NAMESPACE.json` and `PUBLIC_STORAGE.json`
  by resolving each input through its pinned SHA-256 instead of a hardcoded path that no longer
  exists. Staging only: `upload_authorized=false`, no credential, no live provider probe, never
  overwrites existing staging.
- `durable_store.py` - a provider with the guarantees the frozen consumer demands: streamed
  bytes, journal-based resume by offset, and a readback that is fetched from the provider and
  compared by full-byte SHA-256 and length before any tier claim. `ModelScopeHubProvider`
  keeps `endpoint_verified=False` and raises rather than guessing the upload, metadata or
  download endpoints; the token is read from the environment per call and never persisted.

## What is still missing before any training run uses this

1. An authorized durable channel for checkpoints and evaluation artifacts. The earlier grant
   covered exactly one 2.7 GB dataset tar; weights, checkpoints and episode evidence are outside it.
2. A live, authorized endpoint probe so `endpoint_verified` can become true with recorded evidence.
3. A formal admission revision that accepts this provider instead of the Drive transport, because
   `admission.py:97-116` currently requires the Drive-era trio by name.
4. Owner decision on the alternative routes: local Drive commit plus readback through the tunnel,
   or running the formal 250 on the Colab/Kaggle track.

## Tests

```powershell
python -B -m unittest discover -s research/pi0_modelscope_storage_20261030 -p "test_*.py"
```

19 tests, CPU-only, loopback providers only: no hub, no account, no credential. They cover the
negative controls that matter - a provider that returns different bytes is refused, an
interrupted upload resumes from the recorded offset and sends only the missing tail, a journal
that describes different bytes is refused rather than overwritten, and a tampered namespace
never reaches the field checks.
