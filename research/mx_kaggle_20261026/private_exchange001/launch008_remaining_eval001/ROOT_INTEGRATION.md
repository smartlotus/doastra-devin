# Root handoff: concrete remaining-evaluation source

Local integration is complete; remote source publication and actual execution are not performed. This is a fresh finite operational tranche, at most 4800 seconds including setup/hydration, with the original science ledger and only the remaining 22 of 24 units. The old MX008 endpoint remains closed. No optimizer updates or prefix runs are allowed.

## Source publication

Use the existing root-owned private source-dataset transport to publish exactly the seven files under `research/mx_kaggle_20261026/private_exchange001/launch008_remaining_eval001/source/`, enumerated with exact bytes and SHA in the adjacent `SOURCE_PACKET.json`. Use a new private version-1 dataset reference, for example `lotus30/mx008-remaining22-source001` after verifying it does not already exist. Require actual version/privacy metadata and full-byte readback for all seven files. The manifest and launch script are local admission records; they are not extra source-dataset members. No credentials or full capsules are in the source packet.

Do not run build.py against the existing source output, overwrite source/, or publish source_draft001/source_draft002. The existing packet is internally consistent and no production source change was needed in this finishing pass. Any later correction needs an explicit new source version and new hashes; preserve this packet.

The full original packet remains SHA `3eac9bbb59bc44f7888a632661d2fe35b2c13d947961e9438f4968a0aaa80fd9`. Current launch SHA is `7ffb03259dd55d4ec0f964e4e60a15f474bf1308967034beb3ffa028a992a423`; continuation SHA `9f7cfbdb03b84b126f6d3b57cc80c264957ffd645e778b4a3166c298935608c8`; job SHA `48ca09d9fb316701392c931b5d665e823b1f558ff042ca655d7b8494336309d0`.

## Fresh settings and freeze

Base the fresh settings shape on `reports/mx_kaggle_20261026/private_exchange001/launch008_prefix_fix/frozen001/CONFIG.json`, but provide a new kernel_ref, nonce, logical_base, host ownership, private grant and input receipt. Use a fresh Linux home/path tree (for example `/tmp/mx-remaining009`) and update all settings_template paths consistently. Its public result can remain `/kaggle/working/MX_FINAL.json` on the new VM. A fresh endpoint must not share old nonce `0a3bd903377247abb1376a0ea8309f4e`. Never adopt or clear the previous run.

Set source_input_receipt to the actual new private/version1/full-byte verified seven-file receipt; private_input_receipt and bootstrap SHA/path to the real new access-only private dataset. Preserve `total_seconds=4800`, `provider_admission=PROVIDER_ADMISSION_PENDING`, `provider_allocated=false`. Supply a fresh actual quota_receipt for the new kernel_ref with at least4800 GPU seconds and observed time within300 seconds. No fixture receipt is admissible.

After root has prepared those real inputs, execute from the repository root (choose a fresh root-owned SETTINGS path and nonexistent freeze destination):

```powershell
$mxSettings = '<absolute fresh SETTINGS.json>'
$mxFreeze = '<absolute new frozen directory>'
$mxSettingsSha = (Get-FileHash -LiteralPath $mxSettings -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m research.mx_kaggle_20261026.private_exchange001.launch008_remaining_eval001.launch --settings $mxSettings --sha256 $mxSettingsSha --output $mxFreeze
```

Then invoke `launch.submit(mxFreeze, api)` through the existing root-owned provider flow within60 seconds of freeze. It permits only one Save, checks privacy/version1, rejects existing exact kernel references, and sets provider timeout4800. The notebook admits dispatch within900 seconds and starts a fresh runtime ceiling of4800 within the root host upper bound. Root must provision the corresponding original host observer/exchange before submission and reconcile/release the exact provider afterwards.

## Executed entry and finite time

Notebook → original bootstrap/owned process tree → original preparation → new compile_settings → original continuation002.resume → original packet.configure with an additive runtime config → new runtime.supervise → new worker → original scientific_entry.execute. The last step retains mounted_inputs.bind, exact prepared interpreter/environment/package validation, original ledger and original evaluator skip logic. The concrete worker receives the original preparation path. Configuration remains `resume=False` for the fresh supervisor; only the staged science job uses `resume=True`.

Hydration uses packet010's SHA-verified original transport, Store.bind_namespace(manifest, 'mx01'), the original mailbox boundary and exactly two pinned full capsule GETs. The source metadata TAR contains544 files (terminal + readback +542 evidence members). No intermediate training tensors are required. A post-hydration boundary requires3000 seconds credential lifetime before the original stage_access minimum2715. Runtime wall is the lesser of4800 and remaining outer deadline minus90 seconds; wall≤1200 refuses before science. The original600-second publication and600-second drain reserves remain. Setup and GET time cannot add another4800 seconds.

## Verification and exact limits

12 local tests PASS; `INTEGRATION_VALIDATION.json` records the command and tested artifact hashes. The integration tests execute the generated continuation, original Store namespace validation and original BoundaryAccess valid-token path, real544-file metadata extraction, original packet.configure, and both routing substitutions. Provider API responses/tiny capsule bytes and Linux flock are fixtures. The actual remote namespace, live renewal, native model deserialization, Linux owned-process lifecycle and remaining22 scientific episodes must still be verified during root's admitted run. No completion guarantee is made within4800 seconds.

Root's existing complete remote capsule hashes are under `reports/mx_kaggle_20261026/private_exchange001/launch008_result001/checkpoint_readback001/{C0,C1}.json`. Those establish original full bytes, not fresh-VM restoration. The new VM repeats full GET/hash. Output archive omits unchanged final capsules but preserves their immutable references, so recovery requires that archive plus both original capsules. Original whole archive is still not verified; this packet does not fabricate that claim.

Changed in finishing pass: test_integration.py, DELIVERY.md, ROOT_INTEGRATION.md and INTEGRATION_VALIDATION.json only. Root owns exact checkpoint backup; no Git action was taken here.
