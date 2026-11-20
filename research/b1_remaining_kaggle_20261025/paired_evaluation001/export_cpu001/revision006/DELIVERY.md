# Remaining three final exports: prepared, not executed

This separate revision parameterizes the exact CPU005 worker for accepted finals21/32/43. All three are now committed at10000updates. Original `archive_retention.binding(require_archive=True)` and complete state bytes were verified during preparation and subsequent validation. No provider/model/GPU/native call occurred. CPU005 source and old scientific contracts remain unchanged.

Each export preserves1200seconds private CPU/offline,1model construction,1forward call on the same2training anchors,0optimizer updates,0native evaluations and no automatic replay. Only final binding and bridge model/index/path constants change. The original serializer adapter, every other overlay file, worker execution AST and notebook supervision AST are unchanged. Worker explicitly overrides bridge.DEST to the original export output path, so all outputs retain `b1_export_cpu001/export/...` within each separate provider kernel.

| Accepted index | Model | Prepared directory | Proposed new input dataset |
|---|---|---|---|
|21|dose120_seed886102|final021|lotus30/b1-final021-input006/1|
|32|dose30_seed886103|final032|lotus30/b1-final032-input006/1|
|43|dose120_seed886103|final043|lotus30/b1-final043-input006/1|

Each PREPARED.json contains full source/input SHA256, actual source paths, accepted original provider/archive binding and unchanged budgets. Notebook hashes are9a9e7a31754402025c515865d731f4c3ee65c23ccc885b0f894c68062cd1f0bb,15a5709498b3128938dcaa2c24c6c6278e11e091d7f7f9436ffa4103405ad17c,6540d507e3e5fa6409a7fed31055b6be4da54d88b5368ce364faf12a41b32040 respectively. These are immutable prepared sources; do not rebuild over them.

## Root consumption after actual CPU005 success

1. Collect CPU005 through the existing exact-code/full-byte collection flow. `cpu005_success(COLLECTION.json)` requires COMPLETE, original CPU005 source SHA and ref/version, supervisor exit0/no timeout, original serializer bridge PASS with exact1/1/2counts and0native/provider/GPU, registered model and full archived manifest/assets. Test fixtures are explicitly local-only and do not establish real CPU005 success.
2. Root publishes each final's **two actual files** (`state.pt`, `B1_PREDECESSOR_ACCEPTANCE.json`) from its PREPARED.json under the indicated separate private input identity. An optional PACKET.json may accompany them. Do not republish existing CPU005 input or call its hardcoded old publisher for these new states. Root performs exact index and full-byte remote readback and writes the existing receipt schema: status PRIVATE_VERSION1_INDEX_AND_BYTES_VERIFIED, private true, dataset_ref ending/1, files mapping names to exactly bytes+sha256. No input upload was performed by this revision.
3. Root forms a request through the function below, then uses its existing exclusive saved-intent/single-save transport. It retains the first3existing datasets and replaces only the last with the selected new final input. New kernel names below are proposed identities; root checks absence before use. Never submit more than once or use CPU005's consumed ref.

```python
from research.b1_remaining_kaggle_20261025.paired_evaluation001.export_cpu001.revision006 import prepare as p
index = 21  # then32,43, separate private CPU kernels
values = p.request_values(
    p.HERE / f'final{index:03d}',
    f'lotus30/b1-final{index:03d}-cpu-export006',
    f'B1 final{index:03d} CPU006',
    input_readback=ACTUAL_NEW_INPUT_READBACK_PATH,
    cpu005_collection=ACTUAL_CPU005_COLLECTION_PATH,
)
# Root only: ApiSaveKernelRequest(**values), SAVE_AND_RUN_ALL,
# existing reference_dispatch.single_save_transport with a fresh owned attempt.
```

Local validation/test command (no model/provider):

```powershell
python -B -m unittest research.b1_remaining_kaggle_20261025.paired_evaluation001.export_cpu001.revision006.test_prepare -v
```

6tests PASS in3.698s. They exercise actual final metadata and whole-state hashes, original bridge validator for each selected model, wrong index/step/provider rejection, simulated pending43 refusal without writing output, generated source tampering, old failed CPU004 inability to unlock006, tiny explicit full-collection positive fixture and corruption, and exact request/input-readback binding. All3prepared packets separately regenerated in memory and matched. See VALIDATION.json. This is code/input preparation evidence, not actual cloud serialization acceptance.

Resources: cloud preflight retains3GiB+110MiB and2CPU/1interop threads; each outer run1200s. Root owns actual host admission and output readback reserve (existing3GiB+350MiB floor); the earlier audit's active-training reserve is a timestamped snapshot, not a current reservation now that training finished. No resource floor is relaxed and no new generic scheduler is introduced.

Uncovered: new input publication/remote readback, actual CPU005 successful export,006 cloud restore/model serialization/forward/full output collection. No TUI/STOP/controller behavior was changed; the existing provider single-attempt supervisor is reused.360-case science still requires the separately scoped native matrix runner/exposure ledger and frozen finite budget listed in next_execution_audit001/REPORT.md. Preserve the existing negative native case, recover the missing old dose30_seed886101 inference package, and verify existing old dose120_seed886101 package; neither is part of006.

Read project research skill正文/runtime/science/project-map and OpsPipeline mapping; after context compaction reread正文/runtime/science before continuing. Root owns Git backup/shared handoff/provider. No scientific claim is made: these exports merely prepare exact trained inputs for later paired behavior evaluation.
