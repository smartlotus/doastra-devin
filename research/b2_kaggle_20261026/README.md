# B2 local CPU delivery, 26 October 2026

This package receives an existing formal B1 student archive and supplies a pure
accepted-state diagnostic adapter. It makes no provider, policy, physics,
renderer, credential or training calls. It does not own a resource lease or run.

From the project root, validate with:

```powershell
python -B -m unittest research.b2_kaggle_20261026.test_delivery -v
```

The intake CLI is read-only and emits JSON to stdout:

```powershell
python -B -m research.b2_kaggle_20261026.intake --archive .runtime/b1_confirmed_bootstrap_20261024/private_run001/STUDENT_RESULT.tar --acceptance reports/b1_confirmed_bootstrap_20261024/run001/FINAL_ACCEPTANCE_RECOVERED.json --acceptance-sha256 aff9223e7f2ff5728478a4613dd0586bed44d57e59a38ea1982f15eba27b4ffb
```

`diagnostic.diagnose(arrays, episode, task_spec)` accepts ordinary lists from the
actual B1 accepted-action/state ABI and reuses the byte-identical frozen
`predicate_core.py`. It validates N actions/N+1 states, accepted sample time,
rejected proposal accounting and original success. Frame 0 cannot create history;
missing Truth remains UNKNOWN. Truth remains offline-only. This function was
tested on synthetic arrays only, not rerun on historical scientific data.

The source intake currently binds the actual formal first-student ABI (root
941001, dose30/seed886101/final10000). It rejects the older failed same-filename
archive and cannot accept loss curves or checkpoints as a native trace.
It must not be generalized to another root/model by replacing hashes alone.
R0 must bind a new actual producer contract and acceptance to any future intake.
The package does not supply batch deduplication, run accounting or a launcher;
these remain with the existing B2 receiver and shared lifecycle owner.

`build_delivery.py` writes once into the assigned report directory, inventories
existing sources, packages four small files and checks isolated imports. It does
not process old scientific arrays. Repeated build outputs are intentionally not
overwritten. The ZIP contains no input data, checkpoint or credentials. Shared
Drive restoration and lifecycle interfaces remain the sole external transport;
no replacement scheduler, timer, credential exchange or GPU allocation is added.
