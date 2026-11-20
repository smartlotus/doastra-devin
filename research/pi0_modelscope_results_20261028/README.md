# Pi0 ModelScope result export and resource closeout

Implemented: standard-library `artifacts.py`, explicit controller allowlist export,
streaming full-byte SHA-256 verification, and supplied-episode status accounting.
No actual AMD execution, result retrieval, provider persistence or instance release
has been performed by this module. It is a small controller helper, not a cloud
platform, scheduler, downloader, training runner or new state owner.

## Controller interface

Run from a quiescent, exact run directory. The controller supplies an explicit
request JSON; it must review that each named file is a publishable run artifact.
There is no recursive discovery. Logs, CSV, JSON and explicit checkpoint files
are accepted; archive inputs, credential-like path components, traversal, links,
Windows reparse points and duplicate case-folded paths are refused. Name filtering
cannot identify secrets hidden inside an innocuously named log: the run controller
remains responsible for content selection/redaction before declaring the allowlist.

Example request **shape only**, not authorization or a measured allocation:

```json
{
  "run_id": "EXACT_FROZEN_RUN_ID",
  "paths": ["logs/run.json", "metrics/episodes.csv", "checkpoints/fullstate.pt"],
  "budgets": {
    "max_file_bytes": 1,
    "max_total_bytes": 1,
    "max_archive_bytes": 1,
    "min_free_bytes": 3221225472
  }
}
```

Replace all three one-byte caps using actual measured file sizes and approved
free-space headroom; this example intentionally cannot export a real checkpoint.
No missing checkpoint or unobserved episode is synthesized.

```text
python -B artifacts.py export --root EXACT_RUN --request request.json --archive NEW_PATH.zip --manifest NEW_PATH.manifest.json
python -B artifacts.py verify --archive DOWNLOADED_PATH.zip --manifest RETAINED_TRUSTED.manifest.json --budgets budgets.json
python -B artifacts.py summarize --records episode_records.json
```

Both output files must be new, with existing parent directories. The exporter
prehashes each allowlisted file, reserves a conservative ZIP_STORED bound, checks
the 3 GiB disk floor before and throughout copying, streams each file while
rehashing, fsyncs the archive and manifest, then verifies. Failure can leave an
incomplete output for diagnosis; choose a new output identity for another attempt.
No source file is deleted, and existing outputs are never overwritten.

The verifier takes the separately retained trusted manifest, compares the exact
embedded manifest and exact inventory, and reads every file to its end with its
size and SHA-256 checked. It does not extract or write files. Downloading the
manifest only from the same untrusted archive is not independent verification.
The returned archive SHA permits the controller to bind its transport receipt.
Freeze source writers first; this helper rejects observed source changes but is
not an OS sandbox against a malicious concurrent path-replacement process.

Budgets JSON has exactly the four keys shown above. Controller request and
manifest JSON are capped at 1 MiB; allowlists at 4096 files. Reads use 64 KiB
chunks. ZIP_STORED intentionally avoids expensive compression and unbounded
decompression; the controller accounts for its extra full payload copy. Disk
reservation is conservative, not an operating-system allocation or an exclusion
lock against another process consuming disk space.

Episode input is a JSON object containing `expected_episode_ids` (unique strings)
and `episodes` (records with `episode_id`, `status`, plus any original fields).
All expected IDs must have one record; omissions, duplicates and unknown IDs
fail. Allowed status strings are `NOT_RUN`, `TECHNICAL_FAILURE`, `INVALID`,
`UNKNOWN`, `RUNNING`, `QUALIFICATION_PREFIX_COMPLETE`, `VALID_FAILURE` and
`VALID_SUCCESS`. An unexecuted expected episode must be explicitly supplied as
NOT_RUN by its owner. Output preserves all original records/IDs and reports
eight distinct counts. Generic SUCCESS/TASK_FAILURE aliases are rejected.
VALID_SUCCESS/VALID_FAILURE require the original boolean `success` to agree.
INVALID includes initial-success invalidation; UNKNOWN retains potentially partial
execution and is not relabeled a known technical failure or automatically retried.
RUNNING is not a failure. TECHNICAL_FAILURE is an explicit controller disposition
for a known technical failure, separate from the native evaluator's UNKNOWN.

`qualification=true` records and QUALIFICATION_PREFIX_COMPLETE are counted and
preserved but excluded from task denominators, even if a qualification encountered
a VALID_FAILURE envelope refusal. `task_completed` counts nonqualification
VALID_SUCCESS + VALID_FAILURE; `task_expected` also includes invalid, unknown,
running, technical failure and not-run task records. Both denominators and both
success fractions are reported; an empty denominator yields null. This is an
inventory summary, not the frozen paired scientific estimand. The original
`platform_v1/analysis.py` remains authoritative for endpoint/root/condition pairing,
incomplete-design bounds and suppression of incomplete-design point estimates.
No reclassification or scientific acceptance is performed here.

## Proposed resource schedule for this run

One VM and one model process for initial AMD qualification. Within this VM,
serialize model loading, training/inference and any conflicting simulator render
work; lightweight read-only observation can coexist. This is the conservative
scope of this migration trial, not a limit on other independently owned VMs.
Do not allocate more machines or purchase resources through this helper.

Use a **7200-second cumulative qualification cap**, including setup, transfer,
failures and retries, starting at the first billable allocation. Preserve elapsed
time across process restarts. Reserve the final **1200 seconds for closeout**;
stop starting compute at elapsed 6000 seconds or earlier when provider quota/
session expiry leaves only the closeout estimate. These are proposed finite
limits to freeze in the owning controller before launch, not a running timer.
No retry resets the budget. Reassess the 1200-second reserve before admitting a
large export using measured transfer throughput and payload bytes; if insufficient,
begin closeout earlier. A single successful forward is engineering qualification,
not training success or closed-loop task success.

The runner's `wall_seconds` default of 7200 is a **stage ceiling**, not an
additional two hours. Its worker checks `deadline - 120` for a local save; that
120-second reserve is **inside the runner stage**, not added beyond its deadline,
and does not cover independent provider upload/download/release. The outer run
controller must bind a stage duration no larger than
`min(7200, cumulative_deadline - now - closeout_reserve_seconds)`, subtracting
already-spent setup/transfer/earlier-attempt time and any provider expiry limit.
For example, 900 seconds already spent with a 1200-second external closeout
reserve leaves at most 5100 runner seconds, of which the last 120 are for local
save. A remaining stage below its 60-second minimum is not admitted. Recompute
before each stage; don't reset the cumulative deadline on a new process or bind
the default 7200 after setup. This outer budget coordination is a requirement
for root integration, not implemented or demonstrated by this archive helper.

1. Read actual provider identity/quota/expiry and free disk/RAM/VRAM. Verify exact
   run ownership and ROCm/device/environment identity; refuse unknown capacity.
2. Restore only required immutable assets, validating complete byte counts/hashes.
   Do not co-load CUDA/AMD comparison models in the same process to save time.
3. Run the owning plan's minimum finite compatibility/forward/backward probe.
   Measure load/step latency, allocator peak/reserved GPU memory, process RAM and
   filesystem high-water bytes. Full qualification/episodes remain governed by
   that plan's IDs, seeds, stop conditions and success definitions.
4. Proceed to the predeclared measured run only if the remaining time, memory and
   storage cover its worst observed need plus closeout. OOM, device mismatch or
   incompatible kernels are technical failures; do not relabel them task failures
   or silently change batch/precision/scientific scope to manufacture a pass.
5. Quiesce outputs, export, persist, independently retrieve and verify, then ask
   the provider to release this exact instance and verify its terminal allocation
   state. The root/provider owner performs those external effects.

## Storage accounting and evidence still required

Root supplied recorded source metadata, not a fresh cloud observation:

| Asset | Recorded bytes | Identity |
|---|---:|---|
| Official Base | 14,005,618,584 | revision `6e245399ad403ccf02b8112b73cfdc2633068f38`; SHA-256 `8229fd9a7c3c2aafc1e223567b61b5fe3e25eef873bb4233928dbee4bd836303` |
| Data TAR | 2,723,082,240 | SHA-256 `b14f6875a5e195cdf6546db0f694883d021f6fa6bf1f65ec55a8d96c2ed6d5cd` |

Data source: `reports/pi0_min_train_20261021/data_restore_20261025_001/FINAL.json`;
base identity source: project `ASSET_REVISIONS` referenced by root migration report.
Combined recorded bytes: **16,728,700,824** (~15.58 GiB), before decompression,
environment, checkpoints, outputs and export. These bytes do not establish actual
cloud storage capacity, current asset availability or measured peak disk usage.
Historical R3 checkpoint ~2.44 GB is an estimate, not the new full-state size.

Before each material stage, measure and record on the actual VM:

| Storage term | Required observation |
|---|---|
| OS/runtime/dependencies/cache | actual occupied bytes and intended new writes |
| Base weights/cache/staging | actual unique allocation and every simultaneous copy |
| Data TAR + extracted data | TAR bytes, extracted bytes, overlapping lifetimes |
| Training state | measured new full-state bytes: model, optimizer, scheduler, scaler, RNG and sampler; retain previous verified version |
| Diagnostics | actual logs/CSV/trajectory/video bytes; only planned captures |
| Export/download staging | payload total + conservative archive overhead + simultaneous local/download copies |
| Margin | >=3 GiB untouched free space, plus measured variation/next-stage writes |

Record a timestamped stage series of filesystem free/used bytes and owned payload
allocations; maximum observed occupancy is the **measured peak**, while the sum of
simultaneously live projected allocations is a **forecast**. Account for cache
duplicates/hardlinks by actual allocation where supported; don't count one inode
twice or assume provider deduplication. Avoid hard-coded huge disk requests. If
the measured forecast does not fit, stop before transfer/checkpoint/export and
retain the source evidence; this helper does not clean datasets or checkpoints.

## Provider durability and release are not implemented

A local fsync or passing ZIP verification is not cloud durability. Before release,
the provider owner must record: persistent destination outside the ephemeral VM,
exact object/version identity, full upload bytes/hash, actual complete independent
download, and verifier result against the retained manifest. Do not infer these
from a mounted path, successful API request or notebook terminal status alone.
Then record the exact instance identity, actual release request and independent
provider allocation/session-state observation. If that observation is unavailable,
report release UNKNOWN and preserve the receipt; never claim released from a
finished Python process. No automatic deletion or release is implemented here.

## Verification and handoff

`python -B -m unittest -v test_artifacts` ran 13 tests successfully on 2026-10-28
(latest run 0.358 seconds, exit 0).
All test artifacts were tiny temporary files under this directory and removed;
peak fixture data was below 2 MiB. No GPU, network, installation, shared-state
write or provider operation was used. Tests cover roundtrip/source retention,
exclusive outputs, paths/credential names, duplicate/missing allowlists, byte and
disk budgets, omission/addition/tampering/truncation, external manifest mismatch,
stream limits, simulated symlink rejection, episode accounting and source changes.
Windows real symlink creation was not exercised (portable lstat fixture used).
Followup review read `science_next/native.py`, `platform_v1/analysis.py`, relevant
`science_phase_v1/proofs.py` schema checks, and the new runner/worker deadlines.
Added tests preserve all native dispositions, validate success/status agreement,
exclude qualification failures from task denominators and reject generic aliases.

Read for this work: root AGENTS, `.ops/PROJECT.md`, `.ops/PROTOCOL.md`, project
research SKILL and science-first/runtime-capabilities/gpu-coexistence/project-map
references, AGENT_WORKFLOW, RESEARCH_TRACKS and OPS_PIPELINE_PROFILE; global
pipeline-ops SKILL and development protocol. Project owner/state mapping was
retained. New exclusive directory only; Git/checkpoint and shared handoff remain
root-owned. No supplied actual episodes or downloaded cloud artifacts exist here.
Next step: root reviews this helper, freezes budgets from actual VM measurements,
and invokes it against the controller's explicit output list after real execution.
