# MX Kaggle joint environment adaptation

This is an independent environment adapter for the existing MX experiment
(two 250-update arms and 24 evaluation episodes). It does not submit a notebook,
run a model, replace the Colab wrapper, or qualify the experiment.

Local preparation uses the existing entrypoint:

```powershell
./scripts/run.ps1 mx-kaggle-environment-prepare --output .runtime/mx_kaggle_20261025/environment004
```

The named output already exists and is immutable; do not rerun it. The current
prepared packet is `environment004/cold`, whose `MX_ENVIRONMENT.json` SHA is
`73efde64687000b94206fc8e3622ccc9e9bfdd6eda8ac2e22b80520dbfc8e40f`.
`environment001` through `environment003` are superseded preparation evidence.

Preparation verifies packet003's original archive and all 97 member hashes,
then adds eight environment/controller files. It does not change the scientific contract,
original job or Colab wrapper. The isolated import check reads the real MX
metadata with the original production input reader.

The bounded environment supervisor is now implemented. On an admitted Linux
CPython 3.13 runtime with the prepared packet and both original archives mounted:

```python
result = execute(packet, frozen_plan_sha, fresh_owned_work_directory,
                 mounted_training_tar, mounted_native_tar, seconds=1800)
```

`execute` is in `research.mx_kaggle_20261025.execute`; its CLI accepts `--packet`,
`--plan-sha`, `--work`, `--training-archive`, `--native-archive`, and `--seconds`.
It allocates no server and starts no scientific job. Windows preparation remains
available through `scripts/run.ps1`; actual execution requires the admitted
Linux runtime. Write `<work>/STOP` to request termination of environment setup.
Partial installation evidence is retained and never automatically replayed.

One retained Linux session anchor uses child-subreaper semantics to keep orphaned
installers identifiable, including descendants with a new group or session.
PID/start-tick/session checks precede signals. A late STOP, nonzero/unknown exit,
or orphaned background work cannot report successful preparation. The whole
worker (including archive copying and hashing) shares the finite budget.
Normal closeout allows 10 seconds of TERM grace plus bounded 5-second waits;
the anchor independently expires after budget + grace + 5 seconds if the
controller crashes, with at most another 5 seconds of descendant cleanup.
Provider lease/release reserves must include that overhead.

The future scientific supervisor must propagate the returned environment's
`child_environment` and preserve its venv invocation path. It must obtain
`frozen_plan_sha` from its independently frozen binding, not recompute trust
from the mounted manifest. Process-tree closure is not provider VM release.

The adapter verifies both original archive hashes, installs both wheelhouses
offline, preserves both original lock files, and derives a native lock excluding
only the conflicting fsspec 2026.9.0 entry. Training fsspec remains 2026.2.0.
It verifies package versions and the original MuJoCo library SHA. OSMesa must
already be available; this adapter does not install system packages.

MX's actual prefix calls `verify_platform_environment()` and checks the native
library SHA. It does not call the separate historical diagnostic's exact Python
string check. This adapter therefore requires Linux CPython 3.13 and records
both actual and historical Python strings without rewriting either. This
does not change ACT-TIME's separate requirements or prove cross-version native
equivalence: the original same-runtime MX prefix remains mandatory.

Validation: eight real Linux process-tree tests on existing Ubuntu 24.04 WSL
(Python 3.12.3), plus fifteen adapter/entry/lock tests. The latter use tiny real
tar fixtures and simulated installation commands. Cases include STOP, timeout,
TERM-resistant descendants, changed process groups/sessions, controller crash,
and preservation of an unrelated process. The actual 97-file isolated
source/metadata check passed. WSL was used for lifecycle verification only;
no locked joint installation, GPU, model, optimizer or native simulation ran.

Actual input recovery now reuses the original 2.72 GB dataset (all 41 ranges),
final5000 capsule, backbone and training archive after full hash verification.
The 34,088,960-byte native archive was fetched once from its original Drive
object and all 11 manifest assets verified. See `INPUT_REUSE_001.json`.

The native archive is now persisted privately as
`lotus30/doastra-mx-native-environment-20261025-v1/1`. Actual exact-version index,
privacy and full downloaded bytes passed verification. `native.tar.bin` keeps
the original archive bytes intact. The fixed upload attempt is
`.runtime/mx_kaggle_20261025/native_dataset001`; never repeat create.
Use `./scripts/run.ps1 mx-native-transfer reconcile` to revalidate its retained
receipt and provider index. No GPU is allocated by this command. Upload recovery
state stays inside the project; an unknown create result permits reconciliation
only. Six transport tests cover one-create, unknown outcome, pending index,
readback reuse, corrupt bytes and changed version, and pass in both interpreters.

`mx-native-readback` is the completed, single-attempt host recovery helper;
its native001 output already exists. It depends on the existing local legacy
Drive access modules and authenticated host setup. This checkpoint does not
package those legacy modules or credentials as a fresh-clone authorization setup.
Retained data checks do not claim a new provider GET or production transport proof.

The previous mounted-input revision was prepared and locally exercised:
`.runtime/mx_kaggle_20261025/mounted005/cold`, plan SHA
`b36cba0cf4ffce6d9de52be35d6ff4a2dea04b2b448e625ffb1d674e463ca95f`.
Use `scripts/run.ps1 mx-mounted-inputs-prepare --output <fresh .runtime path>`
for preparation; mounted005 already exists and must not be replayed.
Of the original 97 files, 96 remain byte-identical; the independent copy of
`inputs.py` has one exact transport-proof dispatch revision. The original reader
is preserved separately, and the original packet/Colab implementation are unchanged.

The operational revision accepts explicitly verified mounted bytes in place of
a fresh Drive GET. It preserves the original publication evidence, descriptor,
all 41 ordered ranges and full archive hash. No legacy GET receipt is fabricated.
Each scientific process must first call canonical `mounted_inputs.bind(package,
caller_frozen_plan_sha)`; a receipt cannot supply its own trust binding.
Materialization uses the same module's CLI and refuses a prior intent. The
canonical-module delegation is required when running with `python -m`.

Actual isolated Windows CPU execution completed in 28.579 seconds: all 593 assets,
96 episodes, Base24 statistics, final5000 model bytes and paired input batch passed
the original `ready()` checks. Train, prefix, native and job reference that same
reader. Five focused tests and medium review passed. Same-filesystem input files
are hard-linked: consumers must not mutate arrays or original model files.
This is input acceptance only; no neural model was loaded and no simulation ran.
See `MOUNTED_INPUTS_005_VALIDATION.json` for runtime, hashes and limits.

The bounded preparation packet `mounted006/cold` has plan SHA
`0f3aae46b1ad229cffc5517e6b64974e8602e93ffc80183eb0da6e38322e4587`.
Its `cloud_prepare` module connects sealed-source copying, original TAR
reconstruction, joint offline installation, original data staging and the locked
venv input reader inside one bounded process tree. All phases share 1800 seconds,
10 seconds of TERM grace and the existing bounded closeout. A STOP or failed
phase retains evidence and does not replay the attempt.

On an admitted Linux CPython 3.13 runtime with OSMesa, the module CLI accepts
`--packet`, `--plan-sha`, `--work`, `--mounts-json` and `--seconds`.
The JSON maps exactly six keys to actual mounted paths: `training_tree`,
`native_archive`, `data_archive`, `descriptor`, `checkpoint`, and `backbone`.
Use a fresh work directory and caller-frozen plan SHA. The module does not
allocate a server. Provider stop/release integration is still required before
allocating one. Write `<work>/STOP` to stop the owned preparation tree.

Five pipeline fixture tests and five mounted-input tests passed. The frozen
packet passed an actual isolated import/source check, including canonical
binding and the original reader shared by train/prefix/native/job. The fixtures
mock installation and scientific input operations; actual cloud installation,
mounted-byte reconstruction and same-runtime prefix have not run. See
`CLOUD_PREPARATION_006_VALIDATION.json`. A future scientific process must call
canonical `mounted_inputs.bind(package, caller_frozen_plan_sha)` itself;
preparation's reader subprocess cannot transfer its in-memory binding.

The latest frozen packet is now `mounted007/cold`, plan SHA
`4a7df23fb3e4cfcbd591a5e5fde445173984ff64fb501161c79c53a9fe82f719`.
It adds `scientific_entry.py`; earlier frozen packets remain unchanged.
`scientific_entry.command(preparation, plan_sha, job_config, config_sha)` returns
the locked venv command for a future admitted lifecycle without starting it.
It checks actual preparation/closeout receipts, package/venv paths, frozen
source and job configuration, original input receipt and STOP. The child checks
its actual interpreter and environment, binds mounted inputs in its own
canonical module, and calls the original `formal_v1.job.execute()` unchanged.
The config hash must come from the caller's frozen task, not its own receipt.

Six new entry tests and ten related tests pass; the actual frozen packet passes
isolated import/source verification. Original job/prefix/train/native files are
byte-identical to environment004. `SCIENTIFIC_ENTRY_007_VALIDATION.json` records
the scope. These checks do not start the scientific job. This internal entry is
not a standalone admitted launcher: the caller must still provide actual Drive
credentials and boundary exchanges, finite scientific supervision, terminal
publication and verified provider release. In particular, merely setting
`exchange_base` in the config does not create the old Colab host exchange service.

Remaining work: verified provider control, concrete cloud task integration,
actual joint installation and mounted input checks, same-runtime prefix,
formal work and verified resource release. Preparation alone does not admit
the formal job.

Live index inspection confirmed that the existing private training dataset
`lotus30/doastra-original-cp313-environment-20261024-v2/1` contains all 113 original
archive members, expanded into files. The ACT bound v7/1 dataset contains the
required model and backbone. This index check does not replace byte verification.
`expanded_archive.py` retains original TAR framing in the 302,029-byte
`TRAINING_TAR_LAYOUT_001.json`; replaying all original 4.53 GB member bytes matched
the original archive SHA. Six real TAR tests cover PAX/empty files, corruption,
publication races and storage reserve. Future reconstruction must run inside
bounded setup and verify the actual mounted bytes. This is integrated into
mounted006; historical mounted005 is unchanged.

The missing original training data has one fixed private upload attempt at
`.runtime/mx_kaggle_20261025/data_dataset001`. Do not repeat create. Its status is
recorded in CREATE_RESPONSE/CREATE_ERROR and eventual READBACK.json. The entry
`scripts/run.ps1 mx-data-transfer reconcile` checks exact private version1,
index and every payload byte. A provider ZIP is retained and streamed rather
than expanded into a second large copy. Eight tests include actual ZIP fixtures,
unknown create outcomes, corrupt bytes and changed privacy. No server is allocated.

The actual transfer is now complete: private exact version 1 index and full
downloaded bytes passed for
`lotus30/doastra-mx-original-training-data-20261025-v1/1`.
The retained files are the original 2,723,082,240-byte dataset and 20,016-byte
descriptor. `DATA_TRANSFER_001_VALIDATION.json` binds the actual receipt.
Both upload and reconcile exited 0; no transfer remains active. Keep the fixed
attempt and reuse its receipt instead of uploading again.
