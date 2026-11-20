# Version013 diagnostic repair

This is an executable diagnostic revision of the immutable012 wrapper. It does
not resolve the lost012 primary error, authorize a new run, change scientific
workload/budgets, acquire credentials, or call a provider. All original012 files
remain untouched. Root owns any later admission, owner/source/grant preparation,
single submission, observer, closeout and Git backup.

`vm_runner.py` and `build.py` are version copies. The original012 profile schema
`mx.suffix012.kaggle001`, all18/0 scientific scope,9000/6040/4800 budgets,60s
dispatch,180s restore,phase ceilings,host protocol and no-replay checks remain.
The template is byte-identical to012. Root must use a new identity and fresh
receipts if it later admits this revision; do not point it at frozen012/run012.

Dependencies remain immutable: original012 legacy_owned,011 integration
adapter/offline_builder,exact original bundle and Drive reader. New source
staging adds only `diagnostics.py` to the original six uploaded files. The
notebook verifies the diagnostic helper SHA before importing vm_runner; runtime
then verifies the full source manifest. The opaque `.bin` bundle name and all
original bytes remain unchanged.

## Offline build and freeze entrypoints

```text
python -B -m research.mx_kaggle_20261028.suffix013_diagnostics.build stage-code --output <absent-local-source-dir> --dataset-id lotus30/<root-selected-new-private-slug>
python -B -m research.mx_kaggle_20261028.suffix013_diagnostics.build freeze --profile <root-complete-public-profile> --sha256 <actual-profile-sha> --code-directory <staged-source-dir> --output <absent-new-freeze-dir>
```

These commands are offline. The freezer retains original actual source/grant
full-byte verification receipt requirements,finite grant window and fresh root
quota observation; no fake receipt is a substitute. There is no submit command
or new observer. Root can use original support with the unchanged profile ABI
after independently checking this new source manifest and admission. This
package does not prepare or export any owner/grant.

## Diagnostic behavior

Each process mode writes its own `HOME/diagnostics/<mode>/` once. Every phase
writes immutable `NN_PHASE/ENTERED.json`, `EXECUTED.json`, `EXIT.json` and the
first failure writes `PRIMARY.json`. Existing mode directories and receipts are
rejected. `EXECUTED_WITH_ERROR` means the guarded phase attempted work and threw;
it is not a claim of successful process dispatch or scientific execution.

Public failures contain only declared phase/mode,predeclared relative operation
path,error class,integer errno,exact registered filename/filename2,and up to8
known source path/line frames. Absolute paths,unregistered paths,exception
messages,locals,HTTP bodies,raw logs and credentials are excluded. Unknown paths
are `REDACTED_UNREGISTERED`. This finite whitelist intentionally sacrifices
detail outside the declared source/runtime paths.

The actual original adapter and supervisor entry execute with their original
argv in the same retained command process through a diagnostic entry boundary.
This preserves uncaught child errors before the parent owned_run replaces them
with its generic RuntimeError. Script SystemExit0 stays success; nonzero exit
is a failure. Exceptions already handled internally by an unchanged scientific
worker/supervisor cannot be recreated by an outer boundary.

`prepare` now returns structured primary failure for every nonzero continuation
exit and does not read the success-only PIPELINE_RESULT. Missing success output
after returncode0 is still a real FileNotFoundError with a safe path. Parent
failure selection prefers the original child receipt over generic wrapper
failure; it does not turn UNKNOWN into an accepted result.

Public files are now `MX_SUFFIX013_RESULT.json` and
`MX_SUFFIX013_EVIDENCE.json`. EVIDENCE collects actual EXECUTED/GROUP_CLOSED
receipts,first16 bootstrap command EXIT receipts,POSTSETUP/stage/freeze/pipeline
paths and finite diagnostic receipts. Log states distinguish MISSING,
PRESENT_FILTERED_EMPTY and PRESENT_NOTICES. Exit receipts distinguish success
and failure even when both logs are filtered empty. No complete private
preparation/credential receipt body is exported; only whitelisted summaries and
integrity hashes/sizes. Bootstrap is currently at most8 commands;16 is the
collector cap. Journal has7 modes and16 steps/mode maximum.
The credential path may appear as a registered error path, but the collector
does not open or hash the credential file.

## Actual verification and limits

```text
python -B -m unittest research.mx_kaggle_20261028.suffix013_diagnostics.test_diagnostics research.mx_kaggle_20261028.suffix013_diagnostics.test_launch -v
```

14/14 passed. New tests use actual local subprocesses for prepare→failing
after_setup,original adapter-entry error capture,and validate-script
success/failure. They verify primary RuntimeError survives absent PIPELINE,
FileNotFoundError preserves registered path/errno,unregistered credential-like
paths/messages are redacted,receipts reject overwrite,and empty success/failure
logs remain distinguishable. Eight inherited offline launch tests preserve
exact bundle/mounts,manifest/freeze,scope/budget/refusal and phase ordering.

No new cloud/GPU/credential/export/restore/model/native/evaluation operation was
performed. Original retained-subreaper Linux process evidence is unchanged
dependency evidence; new diagnostic wrapping has not received a new Linux or
provider end-to-end qualification. Admission failures before a valid home,
interpreter startup/import failure,hard kill,disk exhaustion or an internally
caught lower-layer error may lack a detailed child receipt. Such absence stays
UNKNOWN. New diagnostics cannot recover the already discarded012 paths or
retroactively establish zero exposure. Root's later exact terminal/quota0
observation is separate from raw collector provider_release_verified:false.
