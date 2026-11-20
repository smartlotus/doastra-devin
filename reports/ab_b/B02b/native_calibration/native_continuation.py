"""One finite continuation of formal002; no scientific retries or new experiment."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import native_formal_entry as entry

HERE, ROOT, RUNTIME = entry.HERE, entry.ROOT, entry.RUNTIME
CONTROL = RUNTIME / "continuation_002"
SDK = ROOT / ".runtime/kaggle_adapter_20261024/venv/Scripts/python.exe"
MANIFEST = ROOT / ".runtime/ab_b_local_20261110/bottleneck_inputs_001/staging/AB_B_BOTTLENECK_INPUT.json"
# Operational waiting is separate from, and cannot extend, frozen cloud caps.
DEADLINE = "2026-11-14T08:00:00+00:00"
FIRST_DEADLINE = "2026-11-14T03:00:00+00:00"
CONTRACT = "48bb66ce027bf1c167c5a168ca7b7e5a13a21fd60083eadc31d28f39957b21c3"


class Halt(RuntimeError):
    def __init__(self, status, reason):
        self.status = status
        super().__init__(reason)


def utc():
    return datetime.now(timezone.utc).isoformat()


def stamp(value):
    return datetime.fromisoformat(value).timestamp()


def write(path, value, *, exclusive=False):
    body = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x", encoding="utf8") as stream:
            stream.write(body)
    else:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(body, encoding="utf8")
        os.replace(temporary, path)


def call(interpreter, script, *args, timeout=180):
    # Capture only bounded helper output. Never persist credentials or signed URLs.
    result = subprocess.run([str(interpreter), "-B", str(script), *map(str,args)],
                            cwd=ROOT, capture_output=True, timeout=timeout)
    if result.returncode:
        raise Halt("NEEDS_RECONCILIATION", f"{script.name} failed (exit {result.returncode}); inspect original intent/evidence")
    try:
        value = json.loads(result.stdout)
    except (ValueError, UnicodeError):
        raise Halt("NEEDS_RECONCILIATION", f"{script.name} returned no unique JSON result") from None
    if not isinstance(value, dict):
        raise Halt("NEEDS_RECONCILIATION", "Expected compact helper object")
    return value


class Operations:
    """Only this adapter calls existing, identity-checking production operations."""
    def __init__(self):
        entry.configure()
        self.spec, self.manifest = entry.load()
        entry.checked(self.spec["contract_id"] == CONTRACT, "Only current formal002 may continue")

    def now(self):
        return time.time()

    def guard(self, shard):
        if any(p.exists() for p in (ROOT/"STOP", RUNTIME/"STOP", RUNTIME/f"shard_{shard:02d}/STOP")):
            raise Halt("PAUSED", "Scoped STOP: no later Save or publication; existing cloud work is unchanged")
        if self.now() >= stamp(DEADLINE):
            raise Halt("OBSERVATION_TIMEOUT", "Finite continuation deadline; original cloud work is unchanged")

    def wait(self, seconds, shard):
        until = time.monotonic()+max(0,seconds)
        while True:
            self.guard(shard)
            remaining = until-time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(30, remaining))

    def state(self, shard):
        folder = RUNTIME/f"shard_{shard:02d}"
        return {key:(folder/name).exists() for key,name in dict(
            prepared="SHARD_PREPARED.json", intent="SAVE_ATTEMPT.json", saved="SAVE_RESPONSE.json",
            transfer="drive_relay/TRANSFER_ATTEMPT.json", accepted="ARCHIVE_ACCEPTANCE.json",
            audited="NATIVE_AUDIT.json").items()}

    def note(self, phase, shard, **fields):
        write(CONTROL/"STATUS.json", dict(observed_utc=utc(), contract_id=CONTRACT,
              phase=phase, shard=shard, automatic_replay=False, **fields))

    def quota(self):
        value = call(SDK, Path(__file__), "quota", timeout=70)["quota"]
        return dict(value["gpuQuota"],quotaRefreshTime=value.get("quotaRefreshTime"))

    def prefix(self, shard):
        entry.load()  # Recheck frozen sources before every transition.
        return entry.accepted_prefix(self.spec, shard)

    def invoke(self, operation, shard):
        return call(SDK, HERE/"native_formal_entry.py", operation, "--shard", shard, timeout=240)

    def expires(self, shard):
        return stamp(entry.base.read(RUNTIME/f"shard_{shard:02d}/SHARD_PREPARED.json")["latest_compute_start_utc"])

    def audit(self, shard):
        return call(sys.executable, HERE/"analyze_native_formal.py", "shard", RUNTIME, "--shard", shard,
                    "--manifest", MANIFEST, "--output", RUNTIME/f"shard_{shard:02d}/NATIVE_AUDIT.json", timeout=600)

    def aggregate(self):
        return call(sys.executable, HERE/"analyze_native_formal.py", "aggregate", RUNTIME,
                    "--output", RUNTIME/"NATIVE_MATRIX.json", timeout=120)

    def partial(self):
        target = CONTROL/("PARTIAL_SNAPSHOT_"+str(time.time_ns())+".json")
        return call(sys.executable, HERE/"partial_closeout.py", RUNTIME, "--output", target, timeout=600)


def observe_until(ops, shard, predicate, deadline):
    failures = 0
    while True:
        ops.guard(shard)
        if ops.now() >= deadline:
            raise Halt("OBSERVATION_TIMEOUT", "Bounded same-Save observation ended; no replay")
        try:
            result = ops.invoke("observe", shard)
        except (Halt, subprocess.TimeoutExpired):
            failures += 1
            if failures >= 3:
                raise Halt("NEEDS_RECONCILIATION", "Three same-identity read attempts unavailable; no mutation repeated") from None
            ops.note("READ_UNAVAILABLE", shard, consecutive_reads=failures)
        else:
            failures = 0
            if predicate(result):
                return result
            ops.note("OBSERVING_SAME_IDENTITY", shard, observed_status=result.get("provider_status",result.get("status","UNKNOWN")))
        ops.wait(min(300, max(0, deadline-ops.now())), shard)


def sequence(ops):
    for stage in ops.spec["shards"]:
        shard = stage["id"]
        ops.guard(shard)
        ops.prefix(shard)
        state = ops.state(shard)
        if state["audited"]:
            ops.prefix(shard+1)  # Existing files alone never count as an audit.
            continue
        if state["intent"] and not state["saved"]:
            raise Halt("NEEDS_RECONCILIATION", "Original Save intent has no response; never resend")
        if not state["saved"]:
            failures = 0
            while True:
                ops.guard(shard)
                expires = ops.expires(shard) if state["prepared"] else stamp(FIRST_DEADLINE if shard == 1 else DEADLINE)
                if ops.now() >= expires:
                    raise Halt("PREPARATION_EXPIRED", "Preserve unsent notebook; no automatic deadline extension")
                try:
                    quota = ops.quota()
                except (Halt, subprocess.TimeoutExpired):
                    failures += 1
                    if failures >= 3:
                        raise Halt("NEEDS_RECONCILIATION", "Quota reads unavailable; capacity remains unknown") from None
                    ops.note("QUOTA_READ_UNAVAILABLE", shard, consecutive_reads=failures)
                else:
                    failures = 0
                    if quota.get("isPayToScaleEnabled") is True:
                        raise Halt("PAID_CAPACITY_REFUSED", "Free-only admission refuses paid scaling")
                    try:
                        admission = entry.quota_admission(ops.spec,shard,quota)
                    except RuntimeError:
                        total,used,reserved = [float(quota[k].removesuffix("s")) for k in ("totalTimeAllowed","timeUsed","timeReserved")]
                        ops.note("WAITING_FREE_GPU", shard, available_seconds=total-used-reserved,
                                 remaining_lease_seconds=sum(s["lease_seconds"] for s in ops.spec["shards"][shard-1:]),
                                 quota_refresh=quota.get("quotaRefreshTime"), prepared_expires_utc=datetime.fromtimestamp(expires,timezone.utc).isoformat())
                    else:
                        ops.note("FREE_CAPACITY_OBSERVED", shard, **admission)
                        break
                ops.wait(min(1800, max(0, expires-ops.now())), shard)
            if not state["prepared"]:
                ops.invoke("prepare",shard)
            ops.guard(shard)
            ops.note("SUBMIT_ONCE",shard)
            ops.invoke("submit",shard)  # Any timeout/error escapes: never repeated.
        if not state["accepted"]:
            if not ops.state(shard)["transfer"]:
                def terminal(value):
                    status = value.get("provider_status")
                    if status in ("ERROR","CANCELED","CANCELLED"):
                        raise Halt("PROVIDER_TERMINAL_FAILURE", "Original provider Save failed; submitted outcomes remain unknown")
                    return status == "COMPLETE"
                observe_until(ops,shard,terminal,min(stamp(DEADLINE),ops.now()+stage["lease_seconds"]+900))
                ops.guard(shard)
                ops.note("PUBLISH_ONCE",shard)
                ops.invoke("publish",shard)  # Same-object reconciliation on uncertainty.
            def archived(value):
                if value.get("status") == "B01_RELAY_NEEDS_SAME_OBJECT_RECONCILIATION":
                    raise Halt("NEEDS_RECONCILIATION", "Original archive publication needs reconciliation; never redispatch")
                return value.get("status") == "B02A_SHARD_ARCHIVED"
            observe_until(ops,shard,archived,min(stamp(DEADLINE),ops.now()+1200))
        ops.guard(shard)
        ops.note("FULL_BYTE_RAM_AUDIT",shard)
        ops.audit(shard)
        ops.prefix(shard+1)
    ops.guard(4)
    result = ops.aggregate()
    return dict(status="MATRIX_RECONCILED", scientific_result=result,
                limitation="Six-root development calibration; no new-method or confirmation claim")


def pins():
    return {name:entry.base.proof(HERE/name) for name in (Path(__file__).name,"native_formal_entry.py")}


def recovery_proof():
    """One explicit recovery of a terminal host wait with zero science intent."""
    import psutil
    previous = RUNTIME/"continuation_001"
    path = RUNTIME/"CONTINUATION_RECOVERY_002.json"
    receipt = entry.base.read(path)
    owner = entry.base.read(previous/"OWNER.json")
    request = entry.base.read(previous/"REQUEST.json")
    report = entry.base.read(previous/"REPORT.json")
    snapshot = entry.base.read(HERE/"CONTINUATION001_SOURCE_SNAPSHOT.json")
    body = snapshot["native_continuation_source"].encode("utf8")
    from hashlib import sha256
    entry.checked(receipt["status"] == "PRE_SAVE_HOST_WAIT_RECOVERY_ADMITTED"
                  and receipt["contract_id"] == request["contract_id"] == report["contract_id"] == CONTRACT
                  and receipt["original_owner"] == owner
                  and receipt["original_report"] == entry.base.proof(previous/"REPORT.json")
                  and receipt["original_request"] == entry.base.proof(previous/"REQUEST.json")
                  and receipt["source_snapshot"] == entry.base.proof(HERE/"CONTINUATION001_SOURCE_SNAPSHOT.json")
                  and snapshot["sources"] == request["sources"]
                  and dict(bytes=len(body),sha256=sha256(body).hexdigest()) == request["sources"]["native_continuation.py"]
                  and entry.base.proof(HERE/"native_formal_entry.py") == request["sources"]["native_formal_entry.py"]
                  and receipt["frozen_contract"] == entry.base.proof(RUNTIME/"CONTRACT_FROZEN.json")
                  and receipt["continuation_deadline"] == DEADLINE
                  and receipt["first_preparation_expiry"] == FIRST_DEADLINE
                  and report["status"] == "NEEDS_RECONCILIATION" and report["reason"] == "ValueError",
                  "Explicit prior host-wait recovery identity differs")
    try:
        live = abs(psutil.Process(owner["pid"]).create_time()-owner["created"]) < .01
    except psutil.NoSuchProcess:
        live = False
    entry.checked(not live, "Original owner is still live; no recovery dispatch")
    entry.checked(not list(RUNTIME.glob("shard_*/SAVE_ATTEMPT.json"))
                  and not list(RUNTIME.glob("shard_*/SAVE_RESPONSE.json")),
                  "Pre-Save recovery cannot replay submitted or uncertain science")
    return entry.base.proof(path)


def dispatch_native(request):
    # Same Windows WMI operation as the project's dispatcher, via already
    # installed pywin32. No PowerShell script or execution-policy change.
    import win32com.client
    service = win32com.client.GetObject("winmgmts:{impersonationLevel=impersonate}!\\\\.\\root\\cimv2")
    startup = service.Get("Win32_ProcessStartup").SpawnInstance_()
    startup.ShowWindow = 0
    process = service.Get("Win32_Process")
    parameters = process.Methods_("Create").InParameters.SpawnInstance_()
    parameters.CommandLine = request["command_line"]
    parameters.CurrentDirectory = request["project_root"]
    parameters.ProcessStartupInformation = startup
    response = process.ExecMethod_("Create",parameters)
    if response.ReturnValue != 0:
        raise Halt("DISPATCH_UNCERTAIN",f"Native WMI returned {response.ReturnValue}; inspect original owner")
    return dict(pid=int(response.ProcessId),return_value=int(response.ReturnValue))


def run():
    import psutil
    ops = Operations()
    launch = entry.base.read(CONTROL/"REQUEST.json")
    entry.checked(launch["contract_id"] == CONTRACT and launch["sources"] == pins()
                  and launch["deadline"] == DEADLINE and launch["recovery"] == recovery_proof(),
                  "Continuation request/source/recovery changed")
    relay = entry.base.transport.relay_module(ROOT)
    with relay.writer(RUNTIME/"sequence_control"):
        # Re-dispatch requires explicit reconciliation, never inferred from a stale PID.
        write(CONTROL/"OWNER.json",dict(pid=os.getpid(),created=psutil.Process().create_time(),
              started_utc=utc(),contract_id=CONTRACT),exclusive=True)
        try:
            result = sequence(ops)
        except Exception as error:
            result = dict(status=getattr(error,"status","NEEDS_RECONCILIATION"),
                          reason=str(error) if isinstance(error,Halt) else type(error).__name__)
            # No locals, credential-bearing exception messages or remote URLs.
            result["exception_frames"] = [dict(file=Path(f.filename).name,function=f.name,line=f.lineno)
                                          for f in traceback.extract_tb(error.__traceback__)]
            if result["status"] != "PAUSED":
                try:
                    result["partial_snapshot"] = ops.partial()
                except Exception as partial_error:
                    result["partial_snapshot_error"] = type(partial_error).__name__
        result.update(observed_utc=utc(),contract_id=CONTRACT,automatic_replay=False,
                      cloud_stop_requested=False,deadline=DEADLINE)
        write(CONTROL/"REPORT.json",result,exclusive=True)
        ops.note(result["status"],None,report=str(CONTROL/"REPORT.json"))
        return result


def start():
    import psutil
    ops = Operations()
    ops.guard(1)
    CONTROL.mkdir(exist_ok=True)
    if (CONTROL/"REQUEST.json").exists():
        # A failed/unknown dispatch is not authorization for another WMI creation.
        owner = entry.base.read(CONTROL/"OWNER.json") if (CONTROL/"OWNER.json").exists() else None
        alive = False
        if owner:
            try:
                alive = abs(psutil.Process(owner["pid"]).create_time()-owner["created"]) < .01
            except psutil.NoSuchProcess:
                pass
        return dict(status="ALREADY_RUNNING" if alive else "EXISTING_DISPATCH_REQUIRES_READBACK",
                    owner=owner,control=str(CONTROL),automatic_replay=False)
    command = subprocess.list2cmdline([sys.executable,"-u","-B",str(Path(__file__).resolve()),"run"])
    request = dict(contract_id=CONTRACT,sources=pins(),deadline=DEADLINE,project_root=str(ROOT),
                   command_line=command,created_utc=utc(),automatic_replay=False,recovery=recovery_proof())
    write(CONTROL/"REQUEST.json",request,exclusive=True)
    response = call(sys.executable,Path(__file__),"dispatch",timeout=25)
    write(CONTROL/"DISPATCH_RESPONSE.json",response,exclusive=True)
    return dict(status="DISPATCHED_OWNER_NOT_YET_VERIFIED",control=str(CONTROL),automatic_replay=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=("start","run","status","quota","dispatch"))
    args = parser.parse_args()
    if args.operation == "quota":
        entry.configure()
        from research.kaggle_adapter_20261024.account import inspect_account
        value = inspect_account()
    elif args.operation == "start":
        value = start()
    elif args.operation == "run":
        value = run()
    elif args.operation == "dispatch":
        value = dispatch_native(entry.base.read(CONTROL/"REQUEST.json"))
    else:
        value = {name:entry.base.read(CONTROL/name) if (CONTROL/name).exists() else None
                 for name in ("OWNER.json","STATUS.json","REPORT.json")}
    print(json.dumps(value,indent=2))
