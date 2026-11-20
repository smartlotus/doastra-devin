# SMOL-085: exact cloud overlay and bounded runtime probe

## Scope and result

This is a new engineering preparation package for L1. No new training, model
construction, model forward, native simulation, download, install, or provider
write has been performed. It preserves all historical STOP/UNKNOWN and budgets.
Root owns deployment, credentials, shared handoff, Git, and the real VM.

`prepare.py` consumes the byte-verified cloud manifest, 083 comparison, 077/078
receipts, cached official package metadata and the actual frozen LeRobot wheel.
It generates `reports/b1_second_task_20261029/smol_runtime085/CONTRACT.json`,
`DECISIONS.json`, `SOURCE_EVIDENCE.json`, and `INPUT_SHA256.json`.

Of the ten differences, only transformers 4.57.6 and tokenizers 0.22.2 are missing
from the cloud manifest. Both exact Linux-compatible artifacts, original URLs,
lengths and SHA-256 are in the contract. Keep the other eight cloud versions:
accelerate 1.15.0, datasets 4.8.5, einops 0.8.2, deepdiff 8.6.2,
fsspec 2026.2.0, imageio 2.38.1, pyarrow 26.0.0, torchvision 0.25.0+cu128.
The LeRobot ranges permit the applicable direct differences. Cloud datasets'
own metadata/ABI remains to be checked live. Installing datasets4.0.0 would also
conflict with frozen dill/multiprocess/fsspec versions. Do not copy the Windows
overlays, or install their Windows wheels into Linux.

Torch2.10.0+cu128, CUDA12.8 runtime, torchvision0.25.0+cu128, LeRobot0.4.4 and
all other original environment packages remain frozen. The base manifest digest
is 008c68fb8cbf2ba08c103d5770bafb1138259768b409dcbe286d4e78fa192c0c.

## Why this is not a training-ready environment

The 22-package Windows list is not the complete Linux Smol extras closure.
LeRobot's actual METADATA requires `num2words>=0.5.14,<0.6.0` for SmolVLA.
The cloud manifest lacks num2words and docopt; num2words0.5.14 requires docopt.
The cached official docopt0.6.2 release has only a source archive. No source build
or substitution is authorized by this package. Exact artifacts are recorded for
a separately bounded acquisition/build decision. SmolVLM's real processor source
requires num2words when called; successful class import cannot discharge this.

The present probe never calls the processor factory, constructs a model, loads
weights, runs a forward or calls an optimizer. A PASS means runtime, selected
policy class import and config construction only. Data/processor integration,
model load, finite forward/loss, real updates/save/resume and closed-loop
behavior all remain untested. No student behavior or scientific efficacy claim
is supported by this engineering package.

## Root consumption sequence

1. Preserve all old runs. Freeze a new named VM admission with source/dataset
   bytes, Linux CPython3.13, T4/CUDA12.8, actual cloud storage reserve, quota,
   single writer, finite budget and explicit release boundary. Use the existing
   Root controller and `scripts/run.ps1` routing; no provider launcher is added.
2. Verify and restore the existing 111-package wheelhouse by its manifest.
   The 4.53GB wheelhouse has not been downloaded or restored by SMOL-085.
3. Through a separate bounded Root acquisition/install stage, obtain the two
   pinned additions and verify their bytes. transformers is platform independent
   and may reuse an exact locally verified wheel; tokenizers must use the Linux
   ABI3 wheel in this contract. Install only those two wheels offline with
   `--no-index --no-deps --no-compile --target /kaggle/working/smol085/overlay`.
   Never modify the frozen base environment. This document is not an install
   receipt. Installation/storage/network budgets must be frozen separately.
4. Compute `probe.overlay_digest('/kaggle/working/smol085/overlay')` with the
   staged probe source (a read-only hash operation) and bind it in a fresh Root
   receipt. Bind the exact `CONTRACT.json` and `probe.py` SHA-256 as well.
5. Run the cloud command below once. Record terminal exit/report and release the
   named runtime through its owner. On failure retain evidence, stop, and propose
   a new revision; do not retry, downgrade packages, reset caps, or edit old gates.

Receipt required fields (all real values; no default receipt is supplied):
`owner="Root"`, `stage="runtime_import_config_only"`, `contract_sha256`,
`probe_sha256`, `issued_epoch`, `expires_epoch` (fresh <=600s), `runtime_id`,
`single_writer_evidence`, `storage_reserve_evidence`, `quota_evidence`,
`release_boundary`, `restored_asset_hash_receipt`, `overlay_path`,
`overlay_tree_sha256`, `wall_seconds=120`, `optimizer_updates=0`,
`model_constructions=0`. The receipt is Root's factual admission record, not a
cryptographic attestation. Root must verify the referenced evidence.

Exact inner cloud command after Root admission (paths are the staged paths):

```sh
timeout --signal=TERM --kill-after=5s 120s python -I -B /kaggle/working/smol085/probe.py --contract /kaggle/working/smol085/CONTRACT.json --receipt /kaggle/working/smol085/ROOT_RECEIPT.json --overlay /kaggle/working/smol085/overlay --output /kaggle/working/smol085/PROBE.json --stop /kaggle/working/smol085/STOP
```

The 120s Python alarm supplies an ordinary report boundary; GNU timeout supplies
the external termination boundary (maximum125s including5s grace). No retry is
allowed. STOP is checked before and after imports. Importing native extensions
may defer a Python signal, so Root must retain the external timeout. A forced
exit can leave no PROBE.json; terminal logs and timeout exit code are then the
failure evidence. Nothing in this package claims arbitrary-instruction pause
or checkpoint/resume for an import process. Output cap is1MiB. Python socket
audit denies ordinary Python networking; Root's cloud job should disable internet
to also enforce the boundary below native libraries.

## Local verification

```powershell
& 'C:/Users/28389/Desktop/doastraforgpt/.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe' -I -B research/b1_second_task_20261029/smol_runtime085/prepare.py
& 'C:/Users/28389/Desktop/doastraforgpt/.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe' -I -B research/b1_second_task_20261029/smol_runtime085/finalize.py
```

`finalize.py` records five harmless tests, syntax validation, source identity and
delivery hashes. Linux/CUDA/class import has not run locally. The next budget
can distinguish dependency/ABI failure from mere metadata completeness; it
cannot distinguish optimization failure from data/behavior failure.
