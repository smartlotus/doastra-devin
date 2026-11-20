# M1 IO V2: a new finite attempt after deployment timeout

The previous CPU attempt is closed with its exact source, source-upload trace,
TimeoutExpired and confirmed release preserved. It did not dispatch the remote native
command. `IO_TIMEOUT_DIAGNOSIS.json` identifies the30s CLI source-upload call: the
17 MiB upload-completion event was followed0.207s later by local stop, with no next
module upload or exec. The exact upload start was not recorded. A real local
subprocess/descendant test also shows a0.2s timeout can return after1.61s while captured
pipes drain; this is evidence of the timeout-boundary risk, not a cloud speed benchmark.

## Changes and evidence

The identical16,926,720-byte science bundle was actually uploaded before renting through
the already qualified Drive API. `STAGED_SCIENCE.json` binds its stable file ID and full
independent provider-byte SHA256 readback. A new VM downloads that exact object; no
large science archive is sent by Colab CLI. The original native worker, fixture, World,
MuJoCo version, counters, frames and tolerances remain unchanged.

The remaining CLI deployment is coalesced into one<=256KiB nonsecret archive, plus
one separate access-only file and one live-control file. Small payload upload has60s,
access upload30s and control25s operation limits within the unchanged900s lease.
No retries or deadline resets are introduced. Admission still requires original
source hashes, actual T0, actual mainline namespace and a new public M1 ticket with
the new plan ID. The old ticket and allocation claim are never reused.

`m1_bootstrap_v2.py` opens a PID-specific persistent log before importing the controller.
Each CLI call records operation/object basename/start/end/configured timeout/error type
without credentials or provider URLs. Release exceptions become RELEASE_UNKNOWN and
are still written in CONTROLLER_EXIT; missing confirmation never means released.
Real separate-process startup failure is tested, including the intentional exception
in the persisted traceback. Controller imports or test fixtures are not cloud execution.

The time envelope remains900s, at most180s native,1CPU/.5sharedCU,49actions/2450physics/
12renders/0scientificroots/0training. Initial deployment must finish before the existing
450s remaining-time boundary. The cloud requires400s remaining before native, preserves
210s native/closeout reserve and bounds preparation and provider operations. A budget
that does not fit fails closed; higher operation allowance does not extend the lease.
Actual VM restoration/native timing and release must still be measured. Prior250.754s
lease and shared costs remain in the prior-closeout lineage, with exact own fee UNKNOWN.

## Launch and control

The alias is `pusht-mainline-m1-api-v2-cpu-20261021`. The public owner supplies fresh
PUBLIC_TICKET.json and private access.json for this version, after reading this PLAN.json.
T0.json and NAMESPACE.json are unchanged copies of real public receipts. The token
must cover the full new lease+120s. Use `Launch_M1_V2.bat`; status/stop/monitor use:

```powershell
python -B -m scripts.colab_cli_20261020.m1_control_v2 preflight
python -B -m scripts.colab_cli_20261020.m1_control_v2 status
python -B -m scripts.colab_cli_20261020.m1_control_v2 monitor
python -B -m scripts.colab_cli_20261020.m1_control_v2 stop
```

Monitor remains read-only; Q/Esc closes it. No resume of an opened diagnostic, no
second VM on ambiguous allocation, and no stale endpoint control. Current local
Windows/WSL/network is still necessary for release; no cloud self-release or host-off
guarantee is added. No browser or web workflow is used while the user suspension holds.
One actual diagnostic then returns raw A/B, storage/environment and release evidence
to the scheduler. It does not start new32, ACT training or a paper.
