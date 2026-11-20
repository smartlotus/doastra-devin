# M1: API-backed read-timing diagnostic

This is the new transport revision under `plans/project_realignment_20261021/CURRENT_DISPATCH.md`.
It does not reopen either closed timing VM or change the original diagnostic worker,
fixture, counters, tolerances or failed compatibility result. No scientific roots or
training are included. The sole question is whether the original read timing reproduces
the saved numeric/RGB observations, and whether complete copy plus forward recreates
the prior discrepancy. Frames 0, 1 and 49 are reported separately for A and B.

## Current preparation and external boundary

The new namespace is `mainline`; alias is `pusht-mainline-m1-api-cpu-20261021`.
The old 17 MiB science bundle is reused without another local copy. A small source-only
overlay contains the supervisor and existing helpers. The cloud restores the original
34,088,960-byte CPython3.13/MuJoCo3.3.7 wheelhouse through exact file ID, size and full
provider SHA readback. Can's3.6.0 environment is not used.

There is no Drive mount or per-VM consent command in this entry. First genuine Desktop
OAuth consent is owned by the scheduler/public transport team. No login, token refresh,
public receipt or launch ticket is fabricated by this module. Public T0 and a NEW M1
ticket remain mandatory. The consumer now uses the actual public `t0_qualify.py`
producer schema `doastra.drive.t0.v1`, including its nested raw receipts. A different
producer schema means preparation is not launch-admitted; bind the actual producer
in a new unrun revision, never rename a false result to PASS.

The public owner supplies these small files:

- `T0.json`: unchanged public `T0_RESULT.json` content: schema/status, `login_result`,
  `independent_process_refresh_result`, actual `probe_receipt` (<=4KiB, provider full-byte
  SHA), `existing_input_receipt` (stable file ID, original bytes/SHA, complete content
  verification) and `source_sha256`. The public probe may use B1 namespace; M1 still
  needs its own namespace and VM probe. Offline booleans are not substituted for this
  actual evidence.
- `PUBLIC_TICKET.json`: status `LAUNCH_ADMITTED_TO_ORIGINAL_OWNER`, task_id `M1`,
  exact owner thread, `m1_plan_id`, `mainline_namespace_sha256`, `t0_sha256` (canonical JSON SHA256 using the existing
  helper), finite allocation authorization expiry, and exact maxima1CPU/0GPU/900s/.5CU/
  180native seconds. Old conditional reservations are refused.
- `NAMESPACE.json`: actual public `export-namespace --line mainline` output, in this
  plan directory. Its provider app property is verified again on the new VM.
- `.runtime/pusht_m1_transport_20261021/private/access.json`: access-only credential
  transferred privately. Never commit, archive or log it. The actual token expiry
  must cover the full lease plus120 seconds, including allocation latency. This finite
  task refuses before allocation if that coverage is unavailable. It adds no renewal
  supervisor and makes no claim of long-running unattended refresh.

## Operations

Use the project root:

```powershell
python -B -m scripts.colab_cli_20261020.m1_control preflight
```

Exit2 means missing public input, with zero paid calls. Only after real T0/ticket and
fresh public scheduling, use `scripts/colab_cli_20261020/Launch_M1.bat`. Status, read-only
monitor and scoped stop are `Status_M1.bat`, `Monitor_M1.bat`, `Stop_M1.bat`. Closing a
monitor does not stop the controller. The launcher uses the existing Windows WMI
mechanism; actual worker independence remains to be verified in the real run.

One immutable allocation claim prevents repeat requests. This diagnostic has no resume:
an opened uncommitted native unit remains UNKNOWN. A new resource version requires the
scheduler's decision; do not delete claims or repeat a native unit. The existing local
controller verifies its exact alias/endpoint and updates bounded cost/lease control.
Its loss expires cloud control; the cloud stops its retained child. VM release still
depends on local Windows/WSL/network and must be actually confirmed, not inferred from
closing a CLI window. No remote self-release claim is made.

Cloud provider stages commit probe, source, environment receipt and an OPENED marker
before native dispatch. Native outputs remain on the VM temporary disk until their
closed JSON-only evidence archive passes provider full-byte SHA readback. Credentials,
logs, arrays and environments are excluded from that evidence archive. A missing final
receipt or RESULT/OWNER_EXIT is reported as unconfirmed/UNKNOWN, never replayed or called
scientific success. Failure/backpressure does not reset the original deadline or costs.

The task ends after raw A/B result, full call ledger, exit/persistence and exact VM
release are reconciled and returned to the scheduler. It never starts prospective32,
dataset export, ACT qualification, formal training or a manuscript automatically.

The user's current web-workflow suspension is in force. No browser connection,
scientific web review, send, resend or page observation is part of M1. Existing
archived reviews remain evidence; new scientific decisions return to the scheduler
in local chat until the user explicitly restores the web workflow.
