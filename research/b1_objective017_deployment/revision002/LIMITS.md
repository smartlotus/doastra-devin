# LIMITS — what revision002 has *not* proven

Read with `READY.md`. Everything below is stated as unproven on purpose: the two
attempt 001 defects are closed by code and offline tests, not by a successful GPU run.

## 1. The derived-slug rule rests on one observation

`lowercase + whitespace run → single '-'` was inferred from a single pair recorded
today: the pair001 title and the ref Kaggle actually saved
(`.../objective017-pair001/SAVE_RESPONSE.json`, kernel 141511588 v1). It is asserted
at import time against three local records, so it cannot silently drift — but that is
self-consistency, not provider documentation. Unknown behaviours the rule does **not**
cover: slug collisions (a provider may append a disambiguating suffix, which would
break `reconcile`'s exact-ref gate in the safe direction), punctuation and non-ASCII
titles (refused outright here rather than extrapolated), titles longer than Kaggle's
own limit, and any future change to Kaggle's title handling. If the pair002 response
names anything other than `lotus30/doastra-b1-objective017-uniform-vs-dx4-pair002`,
`host002.reconcile` raises and the journal stays `UNKNOWN_RECONCILE_NO_RETRY`; that is
a correct outcome, not a replay licence.

## 2. kernelspec acceptance is proven only for the CPU smoke shape

`B1_KERNELSPEC_SMOKE_001.json` proves that the *structure* — nbformat 4 minor 5, one
code cell, `metadata.kernelspec {name: python3}`, `metadata.language_info.name python`
— reaches and executes a cell. The smoke kernel ran with `accelerator: none`, `datasets:
[]`, a 600 s timeout, and its cell body was only `print('KERNELSPEC_OK')`. It did not
exercise the objective017 bootstrap path: three dataset mounts under `/kaggle/input`,
`unique()` hash pinning, the `pair_source.bin` tar extraction, `environment.prepare`
of the cp313 environment, staging, the 570 s supervised child, archiving or the
environment-evidence branch. Papermill reaching cell 1 is not the same claim as the
cell succeeding, and a GPU (`enable_gpu: True`, `NvidiaTeslaT4`) session resolving a
kernel named `python3` has not been observed at all — only the CPU image has.
Byte-level note: the published pair002 notebook (`3c3bd6e8…`) is not the smoke file's
bytes (`41540dee…`, whose structure clone is `e8947de2…`). Those differ only in the
cell-id string (`objective017-cell-00` vs `cell-00`) and JSON key order; `metadata`
and cell source are identical. `test_host002.test_real_attempt_001_journal_admits_a_repair_not_a_replay`
and `test_notebook002` pin that equivalence; the residual risk is that a GPU session's
kernel resolution is still untested.

## 3. The arms' training content has never executed on a real VM

The single-factor discriminator (fresh uniform vs dx4 lateral reconstruction weight
1→4, same saved schedule, same initialisation, 2 × 1000 updates, 908 anchors, 1816
predictions, 0 native) has run **zero** updates on any provider VM: the only real
submission of this notebook died before cell 1 and cost 14.16 GPU seconds. The
training, restoration and prediction paths are exercised only by synthetic in-memory
fixtures and by the offline `accept.py`/`readback.py` recomputation logic; positive
host tests inject the audit result, so no cloud-produced output has ever been accepted.
Whether the two arms differ scientifically is entirely unmeasured.

## 4. Timing is unmeasured

2400 s (900 setup / 600 child / 900 closeout, 300 s operation guard) is a frozen
budget, not an observed fit. Nothing has measured cp313 environment preparation,
staging or the 1816 predictions on a T4, so a timeout inside the real session remains
a live failure mode; the notebook deliberately records `NOTEBOOK_FAILURE.json` and
never replays if that happens.

## 5. Integrity evidence is layered, not uniform

`FROZEN_TREE_BASELINE.json` is self-issued by this revision for the files no earlier
report hashed. External cross-checks do cover: the `host091` trio and its report
(`reports/b1_objective017_deployment/host091/RESULT.json` `files_sha256`), the frozen
pair sources inside the packet (`PACKET_RECEIPT.json` `source_members`, 15+ live
matches), and the recorded test count in
`reports/project_status_20261029/continuation093/B1_ROOT_VERIFICATION.json`. That file
records a command and `tests_run: 18`, **not** file hashes — the task assumed hashes,
so the test re-collects those 18 cases instead of comparing a hash, and the honest
statement is that attempt 001's tree is verified against the baseline plus those
external anchors, not against hashes for every module.

## 6. Out of scope here

No submission, no allocation, no dataset publication, no provider read, no Git
operation, no credential use (`provider_calls: 0` in every revision002 receipt).
`observe.py` and `release.py` remain pinned to attempt 001's `KERNEL` and will refuse
pair002; nobody has built the pair002 observer. Account-level resource release is
never claimed by `host002.close` (`account_resource_release: 'UNKNOWN'`). Attempt 001's
14.16 consumed GPU seconds stay in the campaign total and are not restated as recovered.
