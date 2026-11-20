# MX prospective host dependency entry

The existing observer already separates SDK polling into a child interpreter. The new entry checks the native host before the original observer can create its claim, construct a HostSession, read credentials or make provider calls. It reuses windows_store_bridge.dependency_check (native NumPy/requests/Google and original exporter ABI), then executes a bounded import-only SDK child probe. Host/SDK executable identity must match the explicit arguments. Failed imports, child failures or timeout stop before observation.

Run from C:/Users/28389/Desktop/doastraforgpt with the existing qualified native interpreter:

```powershell
& C:/Users/28389/anaconda3/python.exe -B -m research.mx_kaggle_20261026.private_exchange001.host_dependency010.entry --host-python C:/Users/28389/anaconda3/python.exe --sdk-python C:/Users/28389/Desktop/doastraforgpt/.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe --check-only
```

For an independently frozen, authorized successor, use the same interpreter and flags, omit --check-only, and append --base <new-frozen-directory> --prepared <new-prepared-directory> --output <new-observer-output-directory>. The wrapper calls unchanged launch005.observer.run with those exact paths and the verified SDK executable. Start it through the existing root-owned detached native process launcher, retaining its PID plus creation-time identity. Do not invoke this on closed MX009, clear its claim, or reuse its nonce/output. Root must select the new identity and freeze its science/budget separately; this module defines none.

The original observer still owns source/version verification, per-nonce exclusive claim, host hook, boundary protocol, poll cadence, deadlines and terminal handling. No new background loop, auth route, refresh policy or budget is introduced. No old source/notebook was changed.

Validation: five unit tests passed (0.028s), including wrong host, missing Google dependency, SDK failure/timeout, SDK identity mismatch, and exact delegation. Actual Anaconda host + existing SDK venv import-only preflight passed. No provider/credential/export/model calls, global installs or environment changes. Existing requests dependency warning was emitted by the native environment; it did not fail the imports. This check does not itself validate network/OAuth behavior. The parent's prior ACCESS_AUDIT001.json documents a separate actual DIRECT export+metadata READY with zero OAuth refreshes; it was read as context, not repeated here.

Read project research skill/runtime reference and pipeline-ops with the existing project handoff mapping. Scope is this directory and the corresponding report directory; root owns shared handoff and Git backup. Scientific successor preparation and real boundary acceptance remain pending.
