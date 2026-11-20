# READY — Objective017 attempt 002 (revision002): what Root still has to supply

Prepared offline 2026-10-29. **Nothing here submits anything.** Provider calls: 0.
GPU seconds consumed by this revision: 0. Attempt 001 stays exactly as it closed:
consumed, ERROR after 14.16 GPU seconds, zero scientific execution, never replayed.

## The request attempt 002 will send

| field | value |
|---|---|
| `new_title` | `Doastra B1 Objective017 Uniform vs dx4 Pair002` |
| `slug` / `KERNEL` | `lotus30/doastra-b1-objective017-uniform-vs-dx4-pair002` |
| `dataset_data_sources` | `lotus30/doastra-b1-exposure-qual-20261025/1`, `lotus30/doastra-original-cp313-environment-20261024-v2/1`, `lotus30/doastra-b1-objective017-source001/1` |
| `enable_gpu` / `enable_tpu` / `enable_internet` | `True` / `False` / `False` |
| `session_timeout_seconds` | `2400` |
| `machine_shape` | `NvidiaTeslaT4` |
| `is_private` / `language` / `kernel_type` | `True` / `python` / `notebook` |
| notebook to submit | `C:/Users/28389/Desktop/doastraforgpt/reports/project_status_20261029/revision002/objective017_pair002_lifecycle001.ipynb` |
| notebook sha256 | `3c3bd6e86d865681a303726af0943796c588f701a196d12b0cefb3a2db8b8704` (10975 bytes) |

The slug is **derived, not invented**: `lowercase + each whitespace run as one '-'`,
reproducing the one observation we have (pair001 title →
`doastra-b1-objective017-uniform-vs-dx4-pair001`, the ref the provider actually
saved in `.../host091/objective017-pair001/SAVE_RESPONSE.json`). `request002.py`
re-checks that at import time against three records — the provider response,
`request.ACTUAL_DERIVED_SLUG`, and the literal title text in the frozen
`request.py` — and refuses titles containing characters outside the observed class.
Titles are the only identity the provider can see, so this is the first
Objective017 request whose identity gate can actually be satisfied by a real response.

## Inputs Root must supply (submission is not done here)

1. **Fresh full-bytes readback receipt path.** `request002.prepare` reuses the
   unchanged shared gate, so the receipt file must parse equal to exactly
   `{'status': 'PRIVATE_VERSION1_FULL_BYTES_VERIFIED',
   'ref': 'lotus30/doastra-b1-objective017-source001/1',
   'files': overlay.verify_files(packet001), 'gpu_calls': 0}`.
   Today's provider-verified copy is
   `C:/Users/28389/Desktop/doastraforgpt/reports/project_status_20261028/b1_objective017_deployment/overlay002/READBACK.json`
   (used here only as an offline gate proof). For attempt 002 re-run
   `overlay.reconcile(api, reports/.../overlay002)` against the published private v1
   so the receipt is a new observation, not yesterday's file, and pass that path as
   `readback`.
2. **Provider identity basis.** Root's bounded, **no-retry, no-redirect**
   `send(fields)` SaveKernel adapter plus the authenticated account
   (`research.kaggle_adapter_20261024.account.authenticated_api`). Build the SDK
   message with `request002.sdk_request(fields)` (the shared pump,
   `SAVE_AND_RUN_ALL`). The accepted response must name
   `ref = /code/lotus30/doastra-b1-objective017-uniform-vs-dx4-pair002`,
   `versionNumber = 1`, positive integer `kernelId`. Anything else is recorded as
   `UNKNOWN_RECONCILE_NO_RETRY` and never resent. No credentials are in this revision.
3. **Journal directory.** `.runtime/b1_objective017_deployment/revision002/objective017-pair002`
   must **not** exist before the first `host002.submit` (it is created exclusively;
   a second submit raises `reconcile only, no replay`). Attempt 001's journal
   `.runtime/b1_objective017_deployment/host091/objective017-pair001` must keep its
   current bytes: the guard reads its `HOST_BINDING.json` and `SAVE_RESPONSE.json`,
   and `revision002/FROZEN_TREE_BASELINE.json` plus
   `test_tree_unmodified.py` fail if either is rewritten.
4. **STOP state.** None of these may exist at submit time:
   `.runtime/b1_objective017_deployment/revision002/STOP` (attempt 002 scope),
   `.runtime/b1_objective017_deployment/STOP` (deployment scope),
   `C:/Users/28389/Desktop/doastraforgpt/STOP` (project scope).
   Additionally `.runtime/b1_objective017_deployment/host091/STOP` must stay absent:
   its own status text says `STOP_NO_SUCCESSOR`, so `host002` refuses to treat
   attempt 002 as a successor of a stopped pair001.
5. **Current GPU budget left.** Last recorded reading
   (`reports/project_status_20261029/root_continuation003/B1_OBJECTIVE017_SUBMISSION_001.json`,
   21:32:57+08): **40732.33 s used of 108000 s, reserved 0**, i.e. about
   **67267.67 s remaining**, refresh `2026-10-31T00:00:00Z`. The earlier
   continuation093 reading was 40193.974 s, so it has moved; re-read
   `python -B -m research.kaggle_adapter_20261024.account` immediately before the
   send and confirm 2400 s plus margin fits before the refresh.
6. **Replay pre-flight.** Confirm attempt 001 is still a closed transaction:
   `host002.pair001_replay_condition(sha(notebook))` must return `None`. It already
   does against today's real journal; it returns a refusal reason if the notebook is
   the one pair001 consumed (`b48bf29d…`), if the title derives pair001's kernel, if
   `TASK_COMMITTED.json` appears, if the journal disappears, or if its binding was rewritten.

Call shape once all six are in hand:
`host002.submit(notebook, readback, send)` → on a saved response, `host002.reconcile()`.

## What is explicitly *not* changed

Submitting is not done here; nothing was launched. The scientific contract is
unchanged and unreinterpreted: candidate
`3423e646b6ceda566a2b711b4d0d906bbe463d74bf1314d2ca91470291007094`, 2400 s provider
budget (900 setup / 600 child / 900 closeout, 300 s operation guard), two arms of
**1000 updates** each on the same saved schedule and initialisation, **908** endpoint
anchors, **1816** predictions, **0** native episodes, single factor
dx4 lateral reconstruction weight 1→4. `host002.close` delegates to the untouched
`accept.py`, which recomputes all of it.

## Known gap after the run

`observe.py` and `release.py` still import **attempt 001's** `KERNEL` and refuse any
submission whose ref differs, so they cannot observe or certify release for pair002 as
shipped. Root needs either an equivalent pair002-pinned read-only observer or an
explicit decision before the closure step; `host002.close` itself takes persisted
before/after snapshots, log receipt/body, terminal, source and output paths supplied
by Root, exactly as host091 did.

## Re-verify

```
C:/Users/28389/Desktop/doastraforgpt/.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe -B -m unittest \
  research.b1_objective017_deployment.revision002.test_request002 \
  research.b1_objective017_deployment.revision002.test_host002 \
  research.b1_objective017_deployment.revision002.test_notebook002 \
  research.b1_objective017_deployment.revision002.test_tree_unmodified
```
48 tests, all expected to pass; the pre-existing 50 in
`research/b1_objective017_deployment` (including `host091.test_host`) plus the 4 in
`reconcile038` still pass unchanged, i.e. 102 total.
