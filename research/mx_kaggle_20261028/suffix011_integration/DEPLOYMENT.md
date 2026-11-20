# MX suffix011: consume the existing package in one VM

This connects the proven inside-VM GET to the existing remaining18 supervisor.
It does not allocate, acquire credentials, train, or evaluate. Root remains the
only provider/resource/credential/host/Git owner. Every destination is new;
interrupted identities must be reconciled, not retried or adopted.

Stage these three artifacts in one private code dataset: `adapter.py`,
`offline_builder.py` (byte-identical original helper SHA
`8ad37b4c1d7dee70950b94f49c3a9a135f6d057c50a11d3dc467d753f32fa525`),
and original `drive_transport_models_v2.py` SHA
`442887732886fdaa2477aee965194407ab91d961fcb87fa8c7f4e73a9e360bb1`.
Also mount the existing 6,093,147-byte `MX_SUFFIX010_PREPARATION.tar.gz` SHA
`01e12716ee64eaaa64ab0dd889a5a895507afcf47e3df1cd7c2ae01f1d7357b0`.
No new source framework or checkpoint dataset is necessary.

1. In the new VM, call `python -B <adapter.py> unpack --archive <mounted-existing-archive> --output <new-bundle>`.
   It checks the archive, extracts regular files into an absent directory, checks
   original `FILES.json` SHA and all 144 members. No provider calls.
2. Use the existing CPython3.13 bootstrap and original cloud preparation command
   from the extracted package, with `PYTHONPATH=<new-bundle>/package` and cwd
   equal to that package. Keep actual receipts in place:

   ```text
   <linux-cp313> -B -m research.mx_kaggle_20261025.cloud_prepare --packet <new-bundle>/package --plan-sha 4a7df23fb3e4cfcbd591a5e5fde445173984ff64fb501161c79c53a9fe82f719 --work <new-preparation> --mounts-json <actual-six-mounts.json> --seconds 1800
   ```

   Original six mounts and exact Python package refs are in
   `reports/mx_kaggle_20261026/private_exchange001/launch009_remaining22/frozen001/CONFIG.json`.
   They include original expanded training wheels, native OSMesa archive,
   MX data archive/descriptor, shared step5000 model and backbone. Preserve the
   old configuration as evidence; make a new mounts JSON with current paths.
3. Root writes and hashes a stage config with schema below, and publishes a
   fresh owner access slot. This slot must remain valid for all restore seconds
   at stage entry. The previous CPU VM's restored `/tmp` files no longer exist.

   ```json
   {
     "schema": "mx.suffix011.stage001",
     "automatic_replay": false,
     "bundle": "<absolute-new-bundle>",
     "preparation": "<absolute-closed-new-preparation>",
     "restore_root": "<absolute-absent-restore-directory>",
     "training": "<absolute-absent-training-directory>",
     "output": "<absolute-absent-stage-report-directory>",
     "transport_path": "<mounted-pinned-drive_transport_models_v2.py>",
     "slot": {"path": "<mounted-fresh-access.json>", "sha256": "<actual-slot-sha>"},
     "restore_seconds": 180
   }
   ```

   All five bundle/preparation/restore/training/output directories are disjoint.
   Run `python -B <adapter.py> stage --config <stage.json> --sha256 <actual-stage-sha>`.
   It verifies the bundle, installs only absent original overlay files, performs
   exactly one bounded GET per arm and independently hashes the resulting bytes,
   then invokes the original exact materializer. This creates rebased `FINAL.json`
   and preserves `ORIGINAL_FINAL.json`; it never deserializes tensors. It writes
   `SUPERVISOR_INPUTS.json` with the actual source/final refs and ordered18 IDs.
   It requires room for both 781,138,978-byte restore and copied training sets,
   plus original 2GiB materializer reserve, in addition to prepared runtime/data.
4. Root supplies a complete `ROOT_FIELDS.json`, hashes it, then calls:

   ```text
   python -B <adapter.py> freeze --inputs <stage-output>/SUPERVISOR_INPUTS.json --root-fields <ROOT_FIELDS.json> --sha256 <actual-fields-sha> --output <absent-freeze-directory>
   ```

   `ROOT_FIELDS.json` has exactly three sections: `proposal`, `job`, `supervisor`.
   `proposal` uses a new endpoint+nonce, exact eighteen ordered units, original
   contract SHA, `raw_ledger_gap_preserved=true`, exact inherited native charges,
   inherited elapsed upper5287.942817069, explicit integer `wall_seconds`, and
   `new_native_caps` between `full18_worst_case_new_charges` and
   `native_residual_derived` from the exact assessment. New optimizer updates are0.
   `job` is the existing complete original-compatible job schema, with new endpoint,
   actual prepared package path, original contract SHA/path, fresh run root,
   original MX namespace/transport, actual access/exchange paths and explicit
   storage/access validity/exchange/save/safe-boundary profile. `supervisor`
   supplies `run_root`, `publication_root`, `boot_id`, `logical_base`,
   `wall_seconds`, `publication_seconds`, `stop_grace_seconds`, `close_grace_seconds`.
   See existing `research/mx_suffix010_continuation_20261027/SUPERVISOR.md` for
   exact schema constraints. Stage-derived fields cannot be overridden.
   Freeze invokes the existing exact accounting factory to reject replay,
   inherited-cost changes, cap enlargement and incompatible runtime windows.
5. `FREEZE.json` returns exact `validate_argv`, `supervise_argv`, cwd and
   `PYTHONPATH`. Execute its validate command in the actual prepared locked venv;
   a fixture or source-only PASS cannot replace this. Then root dispatches the
   returned supervise command through the established authorized launch route
   with one live owner host relay for the new mailbox. Preserve existing boundary
   renewal, full per-case and terminal readbacks, STOP, exact closeout, independent
   final readback and actual provider release.

The source adapter does not invent a job profile, endpoint, new grant, budget or
provider receipt. Frozen spec generation and actual validation/execution remain
separate. Restore/setup failures preserve their identity and partial files.

For root's finite budget decision, an explicit candidate is a **5440s supervisor**:
4800s science window +600s terminal publication +30s closeout +10s margin,
STOP grace180s (STOP starts at4620s). New proposal wall4800s. This is a new
successor window; the old0094800s envelope remains charged separately. Preparation
has its original <=1800s ceiling and restore has180s; add an explicit measured
CPython/bootstrap/dispatch reserve in the outer kernel bound. The assessment's
487.942817069s/2427controls gives an indicative3619s for18000controls, but setup,
provider and new cumulative-case publication costs are uncertain. A time limit
stops and preserves; it is not permission to replace UNKNOWN or retry suffixes.
No15000s proposal has been frozen here.

Local verification: `python -B -m unittest research.mx_kaggle_20261028.suffix011_integration.test_adapter -v`.
CPU fixture transport/payloads, fake preparation receipts and disk capacity are
explicit test substitutes. Actual archive bytes, exact original helper, accounting
factory, installer/materializer code and eighteen-case scope are exercised.
