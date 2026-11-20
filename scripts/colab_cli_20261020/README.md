# Project-local Colab CLI

This installs the official `google-colab-cli==0.7.4` in Ubuntu-24.04 WSL,
inside `.runtime/colab_cli_20261020/venv`. It does not change research runs,
the Windows training environment, or the shared Git checkout identity.

## Current mainline collection

The active data owner is `pusht-mainline-collect-cpu-20261020`, a dedicated CPU
VM using OSMesa software rendering. The earlier `pusht-mainline-env-cpu-20261020`
was released after environment verification. Do not create it again to observe
the current cohort or switch the collector to a GPU during native work.

Use `Status_PushT_Collection.bat` or the read-only `Monitor_PushT_Collection.bat`.
`Pause_PushT_Collection.bat` requests a pause at a complete episode boundary;
`Resume_PushT_Collection.bat` accepts only the same clean paused cohort. Duplicate
launches and replay of closed/unknown native roots remain rejected. Closing a
local CLI, monitor or Codex window is distinct from deleting the cloud VM.

The status reader can fall back to authenticated, read-only Jupyter file serving
for this exact endpoint when WSL DNS or a Contents API transfer fails. It never
executes a kernel command, restarts the worker or controls another branch.

## First login

Double-click `Login_Colab_CLI.bat`. Open the printed Google authorization URL,
select the account holding your Colab quota, and paste the resulting code into
that terminal. Do not paste codes into chat or save them in research reports.
Listing sessions does not allocate a VM. Project credentials are stored in
`.runtime/colab_cli_20261020/private/`, excluded from Git.

## Terminal commands

Run these account inventory commands from the project root in PowerShell:

```powershell
scripts/colab_cli_20261020/Colab_CLI.bat sessions
scripts/colab_cli_20261020/Colab_CLI.bat usage
```

The following are historical environment-preparation examples, not current
collection controls. A fresh environment VM should be created only for a new
explicitly budgeted work package:

```powershell
scripts/colab_cli_20261020/Colab_CLI.bat new -s pusht-mainline-env-cpu-20261020
scripts/colab_cli_20261020/Colab_CLI.bat exec -s pusht-mainline-env-cpu-20261020 -f scripts/colab_cli_20261020/cloud_preflight.py
scripts/colab_cli_20261020/Colab_CLI.bat drivemount -s pusht-mainline-env-cpu-20261020
scripts/colab_cli_20261020/Colab_CLI.bat stop -s pusht-mainline-env-cpu-20261020
```

`-f` and upload/download paths are Linux paths as seen by WSL. Relative paths
resolve from the project root; absolute Windows paths must use their `/mnt/c/`
equivalent. Always name the target session. Do not stop somebody else's session.
The `new` example creates a CPU runtime, not a GPU training job.
The wrapper refuses commands for any session outside its named PushT CPU allowlist,
refuses duplicate creation of its registered VM, and does not allocate GPUs.
Global `sessions`/`usage` commands are read-only account inventory.

## Environment deployment

First verify actual runtime Python, disk capacity, account rate and Drive space.
`cloud_setup.py` reuses the existing hash-frozen 1.2 MB environment archive,
requiring Linux x86_64 CPython 3.13. Upload that exact archive to
`/content/doastra_cli_20261020/round2_environment_a5c17671aff06ea2.tar`
after preflight creates the directory. Mount your own Drive, then run
`cloud_setup.py` through `exec -f`. It copies the already verified 4.53 GB
wheelhouse archive from Drive to this VM, checks its SHA-256 and restores the
locked dependencies into an isolated VM environment. It does not rebuild or
redownload the separately completed environment.
Drive output is restricted to `MyDrive/doastra_round2/mainline_pusht/environment`.
It does not construct a policy, train, collect data or run physics.

The existing restore applies 900 s install, 180 s pip-bootstrap,
and 120 s import-check bounds. No automatic retry or GPU allocation is included.
Do not interpret environment import success as real ACT restore qualification.
Download environment results and logs before releasing the explicitly named VM.
Formal training requires the separate qualified dataset and training contract.

## Sources

- https://github.com/googlecolab/google-colab-cli
- https://research.google.com/colaboratory/faq.html

Cloud login, VM execution and environment installation must be reported from
actual receipts. This source delivery by itself does not establish any of them.

## Interrupted-cohort metadata recovery

The additional CPU alias `pusht-mainline-reconcile-cpu-20261021` is restricted to
the finite metadata recovery contract in
`plans/pusht_round2_20261020_v1/RECONCILIATION_READBACK_20261021.json`.
`Mount_PushT_Reconciliation_Drive.bat` provides a visible Google consent terminal.
`cloud_readback_terminal.py` copies original cohort JSON receipts without
starting the collector, changing the old source, or auditing raw archives.
Its recovered bytes and transport hash must be checked before interpretation.
The readback CPU has now been released; do not recreate it from this example.
The current source cohort has no durable owner exit and has not passed the
24/96 training gate. Use `.ops/PROJECT.md` for the exact current closure state.
