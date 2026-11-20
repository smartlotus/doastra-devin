# MX008 remaining evaluation: opaque source archive revision002

Root observed that Kaggle automatically expanded revision001's `recovery_metadata.tar` into544 indexed members when creating `lotus30/mx008-remaining22-source001`. That created dataset remains historical and must not be created again. Revision002 is a separate source packet using `recovery_metadata.tar.bin`, following the existing packet010.tar.bin transport convention. No provider operation was made here; actual new dataset index/full-byte readback remains root's responsibility.

## Exact changes and preservation

- `source/recovery_metadata.tar.bin` contains exactly the same2,314,240 bytes and544 TAR members as001's `recovery_metadata.tar`; SHA `d33a1920d9628ff98110bf7098c1168da1b587f6f8f3907d714f5ed44de47322`.
- build.py emits the opaque filename and manifest schema `mx008.remaining-eval.source002`; continuation.py opens that filename. Runtime and continuation package routes name `launch008_remaining_eval002`.
- Generated continuation/job/launcher hashes are updated consistently. Exactly seven dataset files are still required. The index gate and provider transport have not been weakened to accept expanded members.
- remaining.py is byte-identical to001. Runtime differs only in the package route, continuation template only in that route and the archive filename. Original packet010, continuation002 and all scientific inputs remain exact.
- All predecessor001 files recorded before changes still match PREDECESSOR_FILES.json. Neither001 nor either older draft is overwritten. New operational tranche remains≤4800s including preparation/hydration,600s publication and600s drain; closed008 remains closed; no new training/prefix, no replay of the two valid results, inherited cumulative ledger and remaining22 units remain unchanged.

## Root next action

Publish exactly the seven files listed in this directory's SOURCE_PACKET.json from `source/` to a NEW private version1 dataset, for example `lotus30/mx008-remaining22-source002` after confirming absence. Do not include the local manifest, tests or delivery records. Require actual exact seven-member index, privacy/version and complete bytes/hash readback. This local test does not assert what the new provider index will return.

Use the original host/grant/fresh-endpoint preparation described in001/ROOT_INTEGRATION.md, replacing the source receipt with this new actual seven-file receipt. A fresh kernel/nonce/logical_base and fresh Linux home are still required; do not reuse the old closed008 endpoint. Freeze with this new module:

```powershell
$mxSettings = '<absolute fresh root SETTINGS.json>'
$mxFreeze = '<absolute new root frozen directory>'
$mxSettingsSha = (Get-FileHash -LiteralPath $mxSettings -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval002.launch --settings $mxSettings --sha256 $mxSettingsSha --output $mxFreeze
```

Then root uses `launch008_remaining_eval002.launch.submit(mxFreeze, api)` within60s, under the original single-save/owned-host flow. Never rerun build against this existing source directory. Another correction must create another explicit source version.

Current launch SHA `6dda676f1e0c82ecfe1aa3269fa88e47283017d73dceb78dea0f41391437398c`; job SHA `3be024a6f74e9d0e99315fec369be99b7110a43a4abb86cf53b2447dad101e2c`; continuation SHA `01ca793e5de43f3e498268e2dbd1f4294ecb449377c9923c78b94fa2365a48f2`. SOURCE_PACKET.json binds the full seven-file set.

## Verification and limits

`python -B -m unittest research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval002.test_remaining research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval002.test_integration -q`:13 tests PASS,3.629s. Added regression checks opaque filename/exact seven files, archive byte identity/member count, unchanged scientific implementation and all predecessor hashes. Existing concrete tests exercise generated settings, original namespace API, metadata extraction and original configure/supervisor routing. Provider responses/tiny capsules/Linux flock remain explicit fixtures.

Not performed: actual provider upload/index/readback, live mailbox, real capsule/native model restoration, Linux process ownership,22 remaining episodes or Git backup. These remain root execution/acceptance steps. Source preparation does not imply successful science or complete original archive recovery. Mandatory research/runtime/science/project-map and OpsPipeline instructions read in the preceding uninterrupted context remain applicable; this pass checked no matching002 Python worker before writing.
