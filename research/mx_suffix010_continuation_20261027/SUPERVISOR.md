# Fresh remaining18 supervisor

`job_supervisor.py` implements an actual worker and Linux supervisor, not a hook
collection. It consumes root-selected JSON configuration and its full SHA. There
is no configuration generator that guesses a budget, endpoint or resource grant.
Existing `persistence.py`, its root receipt fixes and previous reports remain
unchanged.

## Concrete entry and dependencies

Stage a **new prospective prepared package** containing the original packet bytes
and these additional frozen source files: `job_supervisor.py`, `persistence.py`,
and original `launch010_suffix001/{runtime,accounting}.py`. Never add them by hot
editing a live frozen package. The original preparation must be complete and
closed: `scientific_entry.command/binding` checks its receipts, original package,
mounted-input identity, locked Python environment, environment overrides and STOP.
The worker also calls `environment.require_runtime` and `mounted_inputs.bind`.

From the prepared source root with `PYTHONPATH` set to that root, execute:

```text
<prepared-python> -B research/mx_suffix010_continuation_20261027/job_supervisor.py validate --config <root-spec.json> --sha256 <root-spec-sha256>
<prepared-python> -B research/mx_suffix010_continuation_20261027/job_supervisor.py supervise --config <root-spec.json> --sha256 <root-spec-sha256>
```

The first command performs input/preparation verification without creating a run
or contacting the provider. The second creates a fresh run, copies exactly the
six accepted original cases, and launches the worker under the original retained
Linux subreaper anchor. The parent process relays only the existing MX boundary
notice format to the existing root observer. It retains PID/start ticks and boot
identity, requests STOP with a grace window, then uses the original exact
`close_group` algorithm to terminate only still-owned descendants if needed.
No archive is admitted until owned-process closure is observed. A separate CPU
process is not affected.

The worker directly constructs original `ShortAuth`, `DriveAPI`, `Store`,
`MXDriveContents` and `MailboxBoundaryAccess`; it obtains initial access, calls
the already delivered persistence execute wrapper, and uses the original
renewable case boundaries. Each result must finish its full per-case capsule
readback before continuing. Root must budget access validity for the entire
case plus capsule persistence. The final publisher uses the original ordered
archive publisher and save-only renewal, including when STOP is present.

The terminal tar captures every public file in the new run: evaluation evidence,
per-case capsules/receipts, current raw ledgers, inherited derived baseline,
STOP, frozen spec, public job reference paths, and closed-process stdout/control
receipts. It verifies every member against pre-archive and current file hashes.
Original input/model/source assets remain their separately verified immutable
sources; this is a complete new **run output** archive, not a duplicate of every
input/model. Access credentials and exchange private trees must stay outside the
run. Final provider receipts and terminal RESULT sit in the disjoint publication
directory; root must retain these references for independent post-release readback.

## Required root spec

Every reference below is `{ "path": <absolute-path>, "sha256": <actual-hash> }`.
These are fields and constraints, not an admitted experiment or sample budget.

| Field | Required value |
|---|---|
| `schema` | `mx.remaining18.supervisor001` |
| `automatic_replay` | `false` |
| `source_root` | New prepared original package root with pinned additions |
| `source_manifest` | Original `MX_EXECUTION_PACKET.json` reference |
| `runtime_sources` | References for all four added successor Python files above |
| `assessment` | Exact ROOT_ASSESSMENT.json retaining six original cases, eighteen suffix units, UNKNOWN gaps and all inherited costs |
| `proposal` | Fresh endpoint, exact eighteen ordered units, original contract SHA, new native caps within derived residual, `raw_ledger_gap_preserved=true`, exact inherited derived native/elapsed values, finite positive integer `wall_seconds` |
| `contract` | Original MX_CONTRACT.json reference |
| `job` | Original-compatible job configuration reference; matching endpoint, contract/run roots, original MX namespace/transport, access and exchange paths, explicit storage/access validity/exchange limits |
| `preparation` | Original completed and process-closed preparation directory |
| `environment_plan_sha256` | Actual original environment plan SHA consumed by preparation |
| `training` | Restored C0/C1 final250 directory |
| `training_finals` | Mapping C0/C1 to the actual FINAL.json references; each original checkpoint SHA is reverified |
| `prefix_evidence` | Exact six original RESULT/npz pairs, no fabricated OPENED/ledger/FINAL |
| `run_root` | Fresh nonexisting output directory, disjoint from inputs and publication |
| `publication_root` | Fresh nonexisting terminal archive/parts/RESULT directory |
| `boot_id`, `logical_base` | Actual new endpoint's existing MX mailbox binding |
| `wall_seconds` | Root-selected new total finite runtime |
| `publication_seconds` | Root-selected terminal publication reserve |
| `stop_grace_seconds` | Root-selected cooperative boundary window, at least job worst_case_safe_boundary_seconds |
| `close_grace_seconds` | Root-selected finite owned-descendant termination grace |

The total must exceed publication + STOP grace + close grace + 10 seconds. The
10 seconds is an explicit process-closeout margin, not inherited scientific
budget. Science window = total − publication − close grace − 10, and the
proposal's new wall may not exceed that window. STOP begins one cooperative grace
before its end. All old009/007 costs remain in the frozen assessment/proposal;
none are interpreted as remaining runtime. No old run is reopened.

## Verification and limits

Run `python3 -B reports/mx_suffix010_continuation_20261027/supervisor001/verify_linux.py`
on Linux for real bounded CPU processes. The tests preserve each actual owner,
command, group-closeout receipt and stdout in a new `linux_cpu_*` report directory.
They cover normal completion, cooperative/existing/deadline STOP, finite-bound
refusal, a new-session descendant, forced closeout, unrelated process survival,
and terminal archive bytes. They do not contact the provider or construct a model.

No complete root spec, real endpoint/grant or new science budget has been frozen
here. Full `validate`/worker/provider execution in the prospective prepared
environment remains required. Long host observer renewal, actual cloud process
independence, hard service termination, post-release independent archive readback,
and provider release remain unverified. `provider_release_verified` deliberately
stays false. Transport persistence is not scientific acceptance; terminal status
always requires root acceptance, even if the original worker exited zero.
