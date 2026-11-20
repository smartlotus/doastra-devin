# Local B1 result tools

These commands never allocate a VM, load a model, train, download, or replay a query.
The existing published input packet and scientific scope remain unchanged. No real
dose120 offline result exists yet; the tests use explicitly synthetic predictions
against the saved teacher inputs and baseline.

Run from the project root with the existing Python interpreter. Every path is
explicit. `candidate` is the original output directory; `intent` is the worker's
adjacent `<output-name>.INTENT.json`.

```powershell
python -B -m research.b1_offline_compare_20261024.receive audit --inputs .runtime/b1_offline_compare_20261024/inputs001 --candidate <output-directory> --intent <original-intent-json>
python -B -m research.b1_offline_compare_20261024.receive seal --inputs .runtime/b1_offline_compare_20261024/inputs001 --candidate <output-directory> --intent <original-intent-json> --archive <new-result-tar>
python -B -m research.b1_offline_compare_20261024.receive receive --inputs .runtime/b1_offline_compare_20261024/inputs001 --archive <returned-tar> --sha256 <expected-transport-sha256> --bytes <expected-transport-bytes> --destination <new-receipt-directory>
```

`seal` returns the exact TAR identity. For remote transport, the expected identity
must come from its separately bound transport receipt; recomputing a hash from an
untrusted received object alone does not establish remote provenance.

The TAR contains `INTENT.json` and original files under `output/`. Reception checks
the exact allowed members, whole archive identity, original model/scope/start
records, teacher actions, causal teacher memory, per-row hashes and execution
environment. It recomputes the dose30/dose120 comparison from saved predictions.
The original summary is preserved unchanged.

Partial attempts are retained as `INCOMPLETE_UNKNOWN_NO_REPLAY`, without a
comparison or automatic rerun. A complete local audit remains
`LOCAL_COMPLETE_RESULT_VERIFIED_NOT_RUNTIME_ACCEPTANCE`: it does not prove CUDA
execution, provider persistence or safe VM release. Training-prefix fit also does
not establish closed-loop success or generalization.

Existing destinations are never overwritten. `LOCAL_AUDIT.json` is published
last; a destination without it is incomplete. After a local reception interruption,
retain that directory and the original TAR, and receive the unchanged TAR into a
new destination. This only repeats local verification, never model computation.

Future cloud execution still needs an explicit qualified runtime, result-return
transport, and original-process closeout binding. These tools do not issue one.
