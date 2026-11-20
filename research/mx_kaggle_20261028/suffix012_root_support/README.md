# MX suffix012 root support

Root-only adapter for the existing producer/export, SDK single save, lifecycle
journal and launch005 observer. This package neither authenticates nor starts an
observer. Import, owner preparation and SDK request construction make no provider
calls. `submit(base, api)` performs provider reads and one guarded save only when
root calls it with the already authenticated API.

The source remains the original immutable MX package. New science is exactly 18
evaluations and zero optimizer updates. Inherited work is 500 updates and six
accepted C0 evaluations (4 success, 2 failure). Actual009 elapsed remains UNKNOWN;
the inherited conservative upper bound is 5287.942817069 seconds. No replay.

## Prepare and export

From project root, choose absent directories and the exact unused kernel ref:

```text
<host-python> -B -m research.mx_kaggle_20261028.suffix012_root_support.support --output <owner-dir> --kernel-ref lotus30/mx-c0c1-eval18-20261028-012
```

Equivalent Python API: `prepare_owner(output, kernel_ref) -> Path`.
It creates `REGISTRATION.json`, `HOST_TEMPLATE.json`, `SETTINGS.json` and
`PREPARED.json`; validates the original producer registration without reading
grants; and creates no private runtime directory. Scope and logical mailbox are
new suffix012 identities. Never reuse an existing owner directory.

Root can then invoke the unchanged export once:

```text
<host-python> -B -m research.mx_kaggle_20261026.private_exchange001.launch005.root_setup export --output <owner-dir>
```

The original export preserves its historical `MX-LAUNCH005-BOOTSTRAP` boundary
string, private ACL handling, minimum3000 requirement and no-repeat behavior.
The new registration scope is `MX-SUFFIX012-<nonce>`. Required export receipt is
`OWNER_SLOT.json`: `path`, `sha256`, `bytes`, `expires_at_epoch`,
`registration_sha256`. This helper never opens its credential body.

## Freeze prerequisites and one save

Use `suffix012_launch.build` to freeze the actual source/grant receipts and
complete public profile. `SETTINGS.json` is a starting template, not an admitted
profile. Root must fill finite storage limits and actual publication/quota data.
The launch builder remains unchanged.

Required profile receipts are:

* `source_input_receipt`: private, integer version, full-byte verified, exact
  owner/slug `ref`, and `files` mapping each name to `sha256` and `bytes`.
* `private_input_receipt`: the same fields plus `expires_at_epoch` and exact
  `access.json` SHA/size. `bootstrap_path` and `bootstrap_sha256` bind it.
* `quota_receipt`: exact `kernel_ref`, `time_quota_verified: true`,
  `observed_epoch` no more than300 seconds old, and at least9000
  `available_gpu_seconds`. This is root's live observation, not a fixture.

The frozen directory must contain original `CONFIG.json`, `notebook.ipynb` and
`FROZEN.json` hashes from the launch builder, and no existing `lifecycle`.
The fresh dispatch window and entire remaining phase budget must still fit.
There are exactly the original five versioned input refs plus the actual
versioned source and grant refs. No fallback to latest. A missed dispatch window
does not authorize changing this frozen package or repeating a prior attempt.

Root calls in its SDK interpreter, using its existing authenticated API:

```python
from research.mx_kaggle_20261028.suffix012_root_support.support import build_request, submit
request, cfg, frozen_receipt = build_request(frozen_dir)  # offline
result = submit(frozen_dir, api)  # ROOT: GET preflight, then one save
```

The request sets private Python notebook, internet, T4 GPU, exact slug/title,
exact notebook bytes, exact dataset refs, `SAVE_AND_RUN_ALL` and
`session_timeout_seconds=9000`. Submit checks dataset privacy/current exact
version and authenticated own-kernel inventory, then rechecks fresh local
deadlines/quota before the original lifecycle intent and attempt.
It uses unchanged `provider_lifecycle.save_once` and `single_save_transport`.
An existing ref, lifecycle, save attempt or ambiguous error requires
reconciliation and forbids another save. A differing returned canonical ref is
preserved and rejected without retry.

Required post-save records are `lifecycle/INTENT.json`, `STATE.json`,
`REQUEST.json`, `PREFLIGHT.json`, `SAVE_ATTEMPT.json`, `SAVE_RESPONSE.json`, and
`SUBMISSION.json` with positive integer `kernel_id`, positive integer `version`
and exact `ref`. `SAVE_ERROR.json` is an UNKNOWN record, not a retry permit.

## Original observer

After exact save, root starts the existing observer once in a process that can
outlive the Agent. The offline function
`observer_argv(base, prepared, output, sdk_python, host_python=None)` checks
frozen source/config and nonce/ref/registration/host/submission bindings and
returns exactly:

```text
<host-python> -B -m research.mx_kaggle_20261026.private_exchange001.launch005.observer --base <frozen-dir> --prepared <owner-dir> --output <absent-observer-dir> --sdk-python <sdk-python>
```

It does not spawn a process or claim the owner. The original observer writes
exclusive `OBSERVER_CLAIM.json`, then `POLL_####.json`, `EVENTS.jsonl`,
`BOUND_HOST.json` after actual verified boot, and `TERMINAL.json` when observed.
It verifies the saved numeric ID/version and exact source before trusting logs.
The `mx_boot` record remains exactly `boot_id`, `endpoint`, `nonce`,
`provider_deadline_epoch`; original host exchange/2700 validity/save180 semantics
are unchanged. Do not create a competing observer or delete a claim.

## Verification and limits

```text
python -B -m unittest research.mx_kaggle_20261028.suffix012_root_support.test_support -v
```

Seven tests passed on Windows with fake SDK/API and the real local producer
validator and original lifecycle. The save-transport context is mocked: no
provider request, credential export, SDK wire qualification, actual observer,
model, training or evaluation was performed. Root owns Git checkpoint/backup.
