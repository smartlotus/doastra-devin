# Prospective MX008 remaining evaluation

## Concrete integration completed, 2026-10-26

The seven-file `source/` packet, `SOURCE_PACKET.json`, and `launch.py` are now locally verified together. See [ROOT_INTEGRATION.md](ROOT_INTEGRATION.md) for the exact current publication/freeze handoff. The older manual integration instructions below describe the internal adapter; root should use the concrete launcher instead of manually reconstructing them. The current packet and both prior draft packets were preserved unchanged during this finishing pass. No rebuild, provider operation, launch, or Git action occurred.

Validation: 12 tests PASS (7 recovery + 5 concrete integration), 2.307 seconds, using `python -B -m unittest research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval001.test_remaining research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval001.test_integration -q`. Exact source/manifest/launcher hashes and byte counts, generated-template consistency, original packet transport namespace ABI, actual recovery metadata extraction, capsule API wiring, original configuration generation, supervisor routing/restoration and finite outer-time calculation are covered. Provider responses, tiny capsule tensors and the Windows-incompatible flock operation are explicitly substituted in the transport test. No actual model restoration, Linux process execution or live mailbox behavior is claimed.

This agent independently read AGENTS, .ops/PROJECT, the complete doastra-research skill, runtime-capabilities, science-first and project-map references, plus OpsPipeline and the project mapping. Applied single-writer scope, immutable original artifacts, no training/replay, cumulative science caps, and root-owned provider/Git control. No matching Python process using this new package was observed before editing its tests/docs.

Implemented and locally tested; not GPU accepted or provider launched. New source/endpoint admission is required. Original closed MX008 is never reopened or changed. Its original terminal remains INCOMPLETE/publication TransportError; recovered original records establish 500 updates and two valid evaluation episodes (home success, shifted-target failure). No new training or prefix work is permitted here.

The new prospective operational tranche has an explicit finite wall cap no greater than **4800 seconds**, with 600 seconds publication reserve and 600 seconds safe drain. This is a new tranche, not claimed unused time from MX008. Original MX008 elapsed/provider costs remain recorded separately. Original scientific caps, seeds, conditions, units and success thresholds do not change. A 4800-second tranche might stop before finishing all 22 episodes; that outcome must be retained, not automatically replayed or given another time budget by this module.

## Root integration

1. Reuse the original qualified package/environment/mount preparation with exact packet010 SHA `3eac9bbb59bc44f7888a632661d2fe35b2c13d947961e9438f4968a0aaa80fd9`. Add only this prospective package's remaining.py and runtime.py as separately admitted source files, with their final SHA values from VALIDATION.json. Do not modify original packet seals or old source revisions. Use a fresh endpoint, nonce, control/run paths, grant and original root admission/host flow. Do not run this adapter against the old008 run.
2. Mount/copy root's exact `sparse_read001` directory (PARTIAL_READBACK.json plus all evidence/run members), original `MX_FINAL.json`, and packet010.tar.bin as readonly recovery inputs. Pin the original PARTIAL_READBACK SHA `9ae78dffc5ccfab07e463902ebf207462c6d79fe13c8b01652624315879b924a` and terminal SHA `bf7773d15265a61736f9acf142019b4e4541be1a1e7db4d3729b5ecf4718d40e`. No credentials are in this input set.
3. Obtain the two exact final full capsules on the new VM through original pinned DriveAPI before starting the supervisor. Root already independently verified their complete bytes, recorded in reports/.../launch008_result001/checkpoint_readback001/{C0,C1}.json; byte existence/integrity is no longer unknown. VM-local full GET/hash verification remains mandatory, since no local checkpoint files were retained by root. The adapter provides a thin original-API helper:

```python
from research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval001.remaining import hydrate_capsules
# Existing original preparation boundary/API factory; no extra provider client.
paths = hydrate_capsules(api_factory, boundary, '/tmp/new-mx-inputs/final-capsules')
# paths = {'c0': '.../C0.pt', 'c1': '.../C1.pt'}
```

4. Run original packet.configure for the fresh prospective workspace, retaining cfg/job resume=False for the *fresh supervisor*. Add the following to a new immutable runtime config, compute its new SHA, and admit it under this source revision:

```python
cfg['remaining_eval_revision'] = {
    'runtime_sha256': sha(new_package / 'runtime.py'),
    'remaining_sha256': sha(new_package / 'remaining.py'),
    'restore': {
        'evidence': '/tmp/new-mx-inputs/sparse_read001',
        'terminal': '/tmp/new-mx-inputs/MX_FINAL.json',
        'packet': '/tmp/new-mx-inputs/packet010.tar.bin',
        'c0': paths['c0'], 'c1': paths['c1'],
    },
}
# Freeze explicit finite values; do not overwrite the old008 config.
cfg['wall_seconds'] = 4800
cfg['publication_seconds'] = 600
cfg['stop_grace_seconds'] = 600
```

The enclosing prospective notebook/provider admission must also cap this new tranche and reserve preparation time within its admitted finite total. `4800` here is a supervisor maximum, not permission to run preparation plus 4800 beyond an outer 4800 deadline: pass the remaining outer allowance if smaller; if no safe publication/drain interval remains, do not start. Original runtime validation still requires wall > publication + drain. Keep original transport SHA, namespace, original scientific source and locked environment validation intact.

5. Route the existing admitted launcher to this command using the original prepared Python and child environment. Keep the existing host observer/mailbox/STOP and independent provider release handling:

```text
<prepared-venv>/bin/python -B -m research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval001.runtime supervise --config <new-runtime.json> --sha256 <new-runtime-sha256>
```

The new supervisor reuses original supervise ownership, finite deadline, process closure, STOP/drain, original Drive publication and final result logic. Its only child-route change targets this package's worker. The fresh child first constructs the new run from original verified metadata and both full capsules, then derives an exclusive resume=True job config. It invokes **original scientific_entry.execute**, retaining exact completed preparation, locked venv/runtime/environment checks and mounted_inputs.bind. Original job skips both FINAL arms and prefix, rechecks all 250 paired inputs, then original native.run skips the two existing results and inherits the cumulative ledger. Runtime guards make any train.run or prefix.run invocation fail before new work.

## Exact budget inheritance and persistence

The original evaluation NATIVE_BUDGET, IDENTITY, TRANSACTIONS and direct charges are copied byte-exact, including elapsed_s, sequence, charged, confirmed and pending=null. Remaining caps are controls22,901; physics1,145,050; renders45,846; neural_calls3,824; scientific_reset22; forward_calls22; model/renderer constructors23 each; data constructors46. There are exactly 22 remaining registered unit IDs, not 24 new episodes. No remaining value is substituted for the original cumulative cap, so prior consumption cannot be reset. MX008 prefix cost49/2450/6 and its500 updates remain separate from this evaluation ledger. MX007's older closed costs also remain separate.

All542 recovered small members and all500 STEP records are retained. Only IDENTITY and FINAL/STATUS checkpoint paths are rebased inside the new run; exact originals of those five files are stored in origin008. Both final full capsules are hash-checked before staging, used by the original strict model restore, and kept in the new VM workspace. They are **not duplicated in the new output archive**: archive_run checks their full SHA again, writes CHECKPOINT_EXTERNAL_REFS.json containing their immutable original Drive IDs/size/hash, and archives all other new-run evidence. Old historical tensors and credentials are never copied or republished. Original Drive objects are never deleted. A future restorer must fetch/verify those external capsules; this is an explicit reference-based recovery package, not a standalone tensor TAR.

Source transplant is one-attempt only. STOP or CONTINUATION_OPENED refuses another execute; paused/failed continuation evidence is preserved. This module does not automatically rebase another attempt or remove STOP. Unresolved/pending native states cannot replay.

## Verification and remaining conditions

Seven local tests pass: real542-member metadata staging with clearly injected tiny fixture capsules; fresh identity/existing-directory refusal; STOP before science; preserved ledger/counters and500STEPs; corrupted capsule refusal; pending/overspent budget refusal; original supervisor child-route/restoration; fixed operational ceiling; original GET IDs/hash interface; output archive excludes tensors while retaining refs/allSTEPs and leaves capsules intact. These checks are combined in seven test cases.

```powershell
python -m unittest research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval001.test_remaining -v
```

No real GPU/model deserialization, mounted fresh-VM strict restore, live mailbox, new provider launch or terminal readback was performed by this agent. Those are execution checks for the admitted root launch, not claims established by fixture tests. Root still must integrate/freeze the new source/config/outer finite envelope, supply actual VM inputs, and use original checkpoint/trajectory verification after execution. The independent reviewer should verify the scientific_entry path and original lifecycle routing before root admission. Git/shared-file writes remain root-only.
