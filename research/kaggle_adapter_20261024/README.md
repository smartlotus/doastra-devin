# Kaggle account integration

Independent of the existing Colab backend. Use the project-local Python at
`.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe` (Kaggle CLI 2.2.5).
`Status_Kaggle.bat` performs read-only authentication and quota inspection.
The token is loaded from the ignored project-local
`.runtime/kaggle_adapter_20261024/private/access_token`; it is never embedded
in uploaded source, reports, or Git. No global environment variables are changed.

The first private GPU smoke test is
`lotus30/doastra-kaggle-probe-20261024-001`, version 1. It requests T4 with a
600-second session timeout, disables Internet, imports Torch, performs one tiny
CUDA reduction, and saves `/kaggle/working/PROBE_RESULT.json`. It performs zero
scientific queries and optimizer updates. The immutable submission intent and
provider response are in `reports/kaggle_adapter_20261024/`.
Do not push this submission again. Inspect this exact kernel's status and output.

The smoke test is not ACT-TIME admission. ACT-TIME still needs a Kaggle-specific
asset/environment bootstrap and original scientific qualification. Do not alter
the historical Colab runs or copy credentials into a notebook/dataset.
Actual quota comes from the authenticated provider response; do not assume a
generic advertised weekly allowance applies to this account.

Every new Kaggle job must pass the local resource policy in
`resource_policy.py` before submission. It derives the task name from the
original work package, carries over the Colab freeze/budget/readback/recovery
rules, and requires an explicit release reserve plus endpoint-release proof.
The policy is declaration-only; it never allocates or cancels a session. See
`docs/KAGGLE_COLAB_RESOURCE_POLICY.md` and
`reports/kaggle_adapter_20261024/KAGGLE_RESOURCE_POLICY_001.json`.

## Verified GPU and B1 input capsule

Probe006 completed with two Tesla T4 devices (15360 MiB each) and an actual
CUDA reduction of 120.0. See `DIAGNOSIS_006.json`. Earlier CPU-only probes are
historical failures, not the current account eligibility state.

`.runtime/kaggle_adapter_20261024/b1_capsule001` contains only an explicit
allowlist: unchanged original `OFFLINE_DIAGNOSTIC.tar`, its manifest, the portable
`capsule.py` restorer, and the existing result auditor `receive.py`. It contains
no credentials or environments. `STAGED.json` binds every file by size/hash.
The original 58,552,320-byte archive and all 46 member hashes have been verified
again. A fresh isolated restoration imports the original worker and verifies the
model, teacher prefix and baseline without importing Torch or making model calls.

The standalone restorer accepts explicit archive, manifest and destination:

```text
python -B capsule.py --archive /kaggle/input/<private-dataset>/OFFLINE_DIAGNOSTIC.tar --manifest /kaggle/input/<private-dataset>/INPUT_MANIFEST.json --destination /kaggle/working/b1-inputs
```

Private dataset `lotus30/doastra-b1-offline-inputs-20261024` version1 is ready.
Kaggle automatically unpacked the TAR into `OFFLINE_DIAGNOSTIC/`, so the example
above applies only where the original TAR exists. Notebook009 located the unique
manifest under `/kaggle/input`, verified its pinned SHA and all 46 original member
hashes; the downloaded result was independently compared with the original local
manifest (`INPUT_READBACK_009.json`). Never assume the mount directory hierarchy.
Attempts007/008 failed before scientific dispatch and must not be replayed.
Restoration does not launch the worker. It refuses existing
destinations and does not change the original scientific scope. A partial failed
restore is retained without a success receipt; use a new destination only for
input restoration, never to replay a scientific attempt.

Qualified dependencies, one-attempt execution binding, and scientific
provider result readback remain required. Kaggle default Torch2.11/vision0.26
must not silently replace original Torch2.10/vision0.25. This is the existing 16-query dose120
comparison, zero optimizer updates; it is not a replacement for the outstanding
training plan or ACT-TIME36.
