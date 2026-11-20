# B1 provider persistence adapter 010

Implemented for a future fresh Kaggle block. No provider call or GPU execution
has been performed for this module. The CPU tests use a memory Store-shaped
fixture and do not qualify cloud persistence or support a scientific claim.

`ProviderBlockHooks` preserves `LocalBlockHooks` staging, control and supervised
child interfaces. `ProviderNativeHooks` preserves its case preparation and fixed
250-second reserve / 850-second complete-cell wall. They replace job reservation,
scope, full diagnostic archives, native dispatch and result/closeout persistence
with `Publisher`. The source `job_prepare004` and all prior runs remain unchanged.

`Publisher` invokes the original `Store.put(source, 'b1', generation, sha, cap)`.
It checks the exact existing namespace, generation, size and digest in its receipt,
then independently streams every provider byte through `api.verify_bytes` into a
hash-only sink. It writes `STUDENT_DISPATCH_PROVIDER.json` only after that succeeds.
A string claiming the provider tier, a `LOCAL:` ID or a local/false receipt is
insufficient. The qualified B1 namespace is reused; this code cannot create one.

Every PUT first records an exclusive fsynced intent; its verified terminal is
written only after readback. An unresolved intent or original Store upload
journal blocks all successors, including closeout. Existing generations are
never automatically submitted again. Cold reservation searches the provider for
the exact full job-ID prefix and refuses any existing objects or incomplete
listing. One root-owned writer is required: the search is not a distributed lock.
The publisher journal and original Store journal must be retained together.
No marker deletion or automatic reconciliation is implemented.

The result allowlist excludes staged deployment, model/teacher input trees and
exchange/private credentials. Failed and partial diagnostics still produce an
archive, but never a successful diagnostic reference without `RESULT.json`.
Unresolved supervised children refuse snapshots. A native cell exceeding its
wall can retain a verified archive but cannot obtain a completion receipt.

## Provided entry and VM preparation

`entry.py` is now a runnable prepared-VM entry. It accepts the actual frozen
job, registration, staging and fresh run paths, uses `successor_scope010`'s real
verifier and checks the six models/checkpoints, deployment, interpreter,
environment, source closure, template/teacher/historical inputs and actual
exchange config before creating the boundary. Its original whole-job clock
includes these checks and is passed unchanged to the hooks and `run_job`.

```bash
python -B -m research.b1_remaining_kaggle_20261025.paired_evaluation001.provider_persistence010.entry \
  --job /path/to/JOB.json --registration /path/to/REGISTRATION.json \
  --staging /path/to/STAGING.json --run /path/to/absent_run010
```

The real Kaggle prepared-VM wrapper, updated deployment assembly and frozen
staging/job artifacts have **not** been created by this task. The entry does not
prepare a VM, install dependencies, mount inputs, mint a slot, run a host relay or
submit a kernel. Root must complete those existing operational steps for a new
finite identity before it can execute this module.

1. Use the successor 010 scope builder and a new job ID, fresh endpoint/kernel
   UUID, slot, work directory and run directory. Retain attempt009's UNKNOWN and
   historical941001; do not call the six-cell prefix builder/preflight for a new
   five-cell scope. This adapter never constructs or changes scientific scope.
2. Use `entry.source_bindings()` for the actual new immutable source set. It
   extends the original lifecycle map with the adapter, successor scope,
   inherited LocalBlockHooks modules and FreshStudent package verifier. Bind
   these sources into the new immutable
   source set, along with inherited `entry_block.py` / `block_job.py`, the existing
   native/runtime source closure and staging. Verify those bytes before execution.
   Each source must appear with the same SHA in deployment assets and
   `runtime.b1_integration_source_sha256`, and match the actual imported bytes.
   The old `production_hooks.source_bindings()` does not include this adapter.
   Do not claim the old D5 local-receipt declaration describes the new job.
3. Verify packet, deployment/source bindings, interpreter and all frozen
   environment/storage conditions through the existing preparation path. Use the
   original `runtime.create(deployment, outer)` to get the T1 boundary with its
   confirmed exchange, existing Store and prebound B1 namespace. Keep the host's
   original renewal loop and finite lease. No credential is constructed here.
4. Invoke the provided CLI once on the prepared VM. It copies the exact frozen
   STAGING bytes into the absent run directory, starts its whole-job clock once,
   and performs the following existing boundary/hooks wiring. This snippet also
   describes the interface if root needs to embed it in another verified entry:

```python
from research.b1_remaining_kaggle_20261025.paired_evaluation001.provider_persistence010.publisher import Publisher
from research.b1_remaining_kaggle_20261025.paired_evaluation001.provider_persistence010.hooks import ProviderBlockHooks

deadline = started_epoch + job['budget']['max_job_seconds']
publisher = Publisher.from_boundary(boundary, job['job_id'],
                                    run_dir / 'provider_journal', deadline)
hooks = ProviderBlockHooks(job, registration, staging, run_dir,
                          started_epoch=started_epoch, python=python,
                          publisher=publisher)
result = run_job(job, registration, run_dir, hooks, started_epoch=started_epoch)
```

5. Stage `max_small_archive_bytes`, `max_result_archive_bytes` and `min_free_bytes`
   explicitly. TAR overhead also counts against the byte cap. Full job closeout
   contains prior delivery TARs plus evidence records; freeze sufficient disk and
   byte budget for that duplication. No cap/floor is expanded by this adapter.
6. `from_boundary` uses the existing Linux `io_common.bounded`, original T1
   restoration and `complete_unit(closeout=...)`. Its outer deadline covers
   credential preparation, PUT and independent GET. Real provider latency,
   token renewal/STOP, cold listing and result closeout still need a bounded
   provider qualification before a future scientific block. Do not replay 009
   to perform that check. Ambiguous PUTs require owner reconciliation; the
   helper deliberately cannot publish a closeout through an unresolved write.

CPU validation from the project root:

```powershell
python -B -m unittest research.b1_remaining_kaggle_20261025.paired_evaluation001.provider_persistence010.test_provider research.b1_remaining_kaggle_20261025.paired_evaluation001.provider_persistence010.test_entry -v
```

The tests also exercise the frozen `verify_reservation`, `verify_persistence`
and `verify_full_diagnostic` against real TAR contents and fixture receipts.
Entry tests run the real successor verifier with fixture identities, mock model/
deployment/environment acceptance and runtime execution, and check the source
map against actual code/TAR-independent deployment bytes. They do not import
the neural model, open native roots or use network requests.
