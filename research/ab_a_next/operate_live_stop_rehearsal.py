"""Prepare an exact private Kaggle rehearsal and send its two Drive commands."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import operate_cloud_audit as audit
from live_stop_rehearsal import FILES, FIELDS, SAFE_BOUNDARY, mailbox, request_value

RUN = "ab_a_next_live_stop_20261115_001"
REF = "lotus30/doastra-ab-a-next-live-stop-20261115-001"
EXACT_VERSION = 2
RECOVERY_VERSION = 3
FOLDER_ID = "1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am"
PLAN = audit.TASK / "plans/20261112_ab_a_next/live_stop_rehearsal_001"
DRIVE_SOURCE_SHA256 = "df966e19dc16fa498b0feb827a7553fa47c110d549436bc24af79fea94c83292"
audit.FOLDER = audit.PROJECT / ".runtime/ab_a_cloud" / RUN


def drive_session():
    legacy = audit.PROJECT / ".runtime/ab_a_native_env/research/ab_a"
    sys.path[:0] = [str(audit.PROJECT), str(legacy)]
    from operate_a02_ci_publish import drive_session as existing_drive_session
    return existing_drive_session()


def notebook(spec):
    sources = {
        name: Path(__file__).with_name(name).read_bytes()
        for name in ("qualification_process.py", "live_stop_rehearsal.py")
    }
    sources["drive_export.py"] = (audit.PROJECT / "research/act_cloud_first/drive_export.py").read_bytes()
    if hashlib.sha256(sources["drive_export.py"]).hexdigest() != DRIVE_SOURCE_SHA256:
        raise ValueError("Reviewed Drive source changed")
    pins = {name: hashlib.sha256(body).hexdigest() for name, body in sources.items()}
    payloads = {name: base64.b64encode(body).decode("ascii") for name, body in sources.items()}
    code = f"""import base64, hashlib, json, signal, sys, time
from pathlib import Path
root = Path('/kaggle/working')
assert Path.cwd().resolve() == root
sys.dont_write_bytecode = True
spec = {spec!r}
work = root / spec['run_id']
work.mkdir(exist_ok=False)
pins = {pins!r}
for name, payload in {payloads!r}.items():
    body = base64.b64decode(payload, validate=True)
    assert hashlib.sha256(body).hexdigest() == pins[name]
    (work / name).write_bytes(body)
sys.path.insert(0, str(work))
from drive_export import DriveSession, load_secret
from live_stop_rehearsal import archive, mailbox, rehearse, request_value
from qualification_process import publish

def expire(*args):
    raise TimeoutError('Rehearsal lease reached')

stage = 'secret'
signal.signal(signal.SIGALRM, expire)
signal.alarm(390)
try:
    drive = DriveSession(load_secret())
    stage = 'live_control'
    result = rehearse(work, spec, drive, deadline=time.monotonic()+270)
    stage = 'archive'
    receipt = archive(work, spec, drive)
    publish(root / 'LIVE_STOP_RECEIPT.json', dict(result, **receipt, status='FULL_BYTE_SHA256_PASS'))
    mailbox(drive, spec, 'proof', request_value(spec, 'COMPLETE',
            checkpoint_sha256=result['checkpoint_sha256'], archive_file_id=receipt['uploaded']['file_id']))
    print('LIVE_STOP_ARCHIVED')
except Exception as error:
    publish(root / 'LIVE_STOP_FAILURE.json', dict(run_id=spec['run_id'], stage=stage,
            error_type=type(error).__name__, automatic_replay=False))
    print('LIVE_STOP_INCOMPLETE', stage, type(error).__name__)
finally:
    signal.alarm(0)
"""
    compile(code, "live_stop_kaggle", "exec")
    value = dict(nbformat=4, nbformat_minor=5,
                 metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")),
                 cells=[dict(cell_type="code", id="drive-stop-resume", metadata={}, execution_count=None,
                             outputs=[], source=code.splitlines(keepends=True))])
    return (json.dumps(value, separators=(",", ":")) + "\n").encode(), pins


def prepare():
    audit.guard()
    spec_path = audit.FOLDER / "DRIVE_IDS.json"
    drive = drive_session()
    with drive.request("GET", f"{FILES}/{FOLDER_ID}", params={
            "fields": "id,shared,trashed,capabilities(canAddChildren)"}) as response:
        folder = response.json()
    if folder != dict(id=FOLDER_ID, shared=False, trashed=False, capabilities={"canAddChildren": True}):
        raise ValueError("Existing destination is not confirmed private and writable")
    if spec_path.exists():
        spec = audit.read(spec_path)
    else:
        with drive.request("GET", FILES + "/generateIds", params={"count": 3, "space": "drive"}) as response:
            ids = response.json()["ids"]
        if len(set(ids)) != 3:
            raise ValueError("Three reserved object identities required")
        spec = dict(run_id=RUN, trial=uuid.uuid4().hex, folder_id=FOLDER_ID,
                    request_id=ids[0], proof_id=ids[1], archive_id=ids[2])
        audit.write(spec_path, spec)
    for role in ("request", "proof"):
        intent = audit.FOLDER / (role.upper() + "_CREATE_INTENT.json")
        waiting = request_value(spec, "WAIT")
        if not intent.exists():
            audit.write(intent, {"role": role, "id": spec[role + "_id"]})
            metadata = dict(id=spec[role + "_id"], name=RUN + "_" + role,
                            parents=[FOLDER_ID], description=json.dumps(waiting, separators=(",", ":")))
            with drive.request("POST", FILES, params={"fields": FIELDS}, json=metadata):
                pass
        if mailbox(drive, spec, role) != waiting:
            raise ValueError("Existing mailbox is not in the original state")
    body, pins = notebook(spec)
    PLAN.mkdir(exist_ok=True)
    path = PLAN / "notebook.ipynb"
    if path.exists() and path.read_bytes() != body:
        raise ValueError("Frozen notebook changed")
    if not path.exists():
        with path.open("xb") as file:
            file.write(body)
    binding = dict(spec, ref=REF, notebook_sha256=hashlib.sha256(body).hexdigest(), source_pins=pins,
                   manual_saved_version=EXACT_VERSION, private=True, enable_gpu=False,
                   enable_internet=True, session_timeout_seconds=480, live_control_seconds_cap=270,
                   scope="Synthetic live transport and process fixture", automatic_replay=False)
    audit.write(PLAN / "BINDING.json", binding)
    return {"status": "PREPARED", "ref": REF, "cpu_only": True}


def binding():
    value = audit.read(PLAN / "BINDING.json")
    body = (PLAN / "notebook.ipynb").read_bytes()
    if value["ref"] != REF or value["run_id"] != RUN or hashlib.sha256(body).hexdigest() != value["notebook_sha256"]:
        raise ValueError("Frozen rehearsal source differs")
    return value, body


def draft(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    audit.guard()
    spec, body = binding()
    attempt = audit.FOLDER / "DRAFT_SAVE_INTENT.json"
    if attempt.exists():
        raise ValueError("Reconcile the original draft Save")
    absence = targeted_absence(api, REF, {"ref": "lotus30/doastra-ab-a-next-a2-legacy-scalar-20261114-001"})
    audit.write(attempt, dict(ref=REF, target_version=1, absence=absence,
                             source_sha256=spec["notebook_sha256"], automatic_replay=False))
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = REF, REF.split("/")[1]
    request.text = body.decode("utf-8")
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_internet = True, True
    request.enable_gpu, request.enable_tpu = False, False
    request.session_timeout_seconds = spec["session_timeout_seconds"]
    request.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    audit.guard()
    with api.build_kaggle_client() as client, single_save_transport(client):
        raw = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    saved = dict(ref=raw["ref"].removeprefix("/code/"), version=raw["versionNumber"], kernel_id=raw["kernelId"])
    audit.write(audit.FOLDER / "DRAFT_SAVE_RESPONSE.json", saved)
    if saved["ref"] != REF or saved["version"] != 1 or type(saved["kernel_id"]) is not int:
        raise ValueError("Returned draft identity differs")
    return dict(saved, status="PRIVATE_QUICK_SAVE")


def inspect(api, *, version=EXACT_VERSION):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiGetKernelSessionStatusRequest
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    spec, body = binding()
    def request(kind):
        value = kind()
        value.user_name, value.kernel_slug = REF.split("/")
        value.version_label = "v" + str(version)
        return value

    latest = ApiGetKernelRequest()
    latest.user_name, latest.kernel_slug = REF.split("/")
    actual = sdk_read(api, "get_kernel", latest)
    saved = audit.read(audit.FOLDER / "DRAFT_SAVE_RESPONSE.json")
    meta = actual.metadata
    def cells(source):
        return ["".join(c["source"]) for c in json.loads(source)["cells"] if c["cell_type"] == "code"]

    if (meta.id != saved["kernel_id"] or meta.ref != REF or not meta.is_private
            or meta.enable_gpu or meta.enable_tpu or not meta.enable_internet
            or cells(actual.blob.source) != cells(body)):
        raise ValueError("Saved rehearsal source, privacy, or runtime differs")
    if meta.current_version_number == 1:
        return {"status": "PRIVATE_QUICK_SAVE_ONLY", "version": 1}
    if version == RECOVERY_VERSION and meta.current_version_number == EXACT_VERSION:
        return {"status": "AWAITING_RECOVERY_VERSION", "observed_version": EXACT_VERSION,
                "expected_version": version}
    if meta.current_version_number != version:
        raise ValueError("Reconcile the intended saved version")
    exact = sdk_read(api, "get_kernel", request(ApiGetKernelRequest))
    if exact.metadata.id != meta.id or cells(exact.blob.source) != cells(body):
        raise ValueError("Version-specific source differs")
    state = sdk_read(api, "get_kernel_session_status", request(ApiGetKernelSessionStatusRequest)).status.name
    drive = drive_session()
    proof = mailbox(drive, spec, "proof")
    return dict(status=state, version=version, proof=proof)


def attempt_folder(version):
    if version == EXACT_VERSION:
        return audit.FOLDER
    if version != RECOVERY_VERSION:
        raise ValueError("Unsupported saved rehearsal version")
    folder = audit.FOLDER / f"saved_v{version}"
    folder.mkdir(exist_ok=True)
    return folder


def recovery_guard(spec, proof=None):
    report = audit.TASK / "reports/ab_a_next/live_stop_rehearsal_001"
    failure = audit.read(report / "V2_FAILURE_RECONCILIATION.json")
    if (failure["kernel_id"] != 145145744 or failure["version"] != EXACT_VERSION
            or failure["application_status"] != "FAILED_BEFORE_FIRST_DRIVE_MAILBOX_READ"
            or any(failure[key] is not False for key in ("stop_sent", "resume_sent", "child_start_evidence",
                                                        "archive_intent_seen", "automatic_replay"))
            or any((audit.FOLDER / name).exists() for name in ("STOP_INTENT.json", "RESUME_INTENT.json",
                                                              "LIVE_STOP_ARCHIVE_INTENT.json"))):
        raise ValueError("Recovery requires the closed v2 failure before any committed work")
    preflight_path = audit.FOLDER / "RECOVERY_PREFLIGHT.json"
    if preflight_path.exists():
        preflight = audit.read(preflight_path)
        if (preflight.get("run_id") == RUN and preflight.get("trial") == spec["trial"]
                and preflight.get("target_version") == RECOVERY_VERSION
                and preflight.get("result") == {"stage": "drive_metadata", "oauth_http": 200,
                                               "object_http": {"folder": 200, "request": 200, "proof": 200}}):
            return
    # The exact saved source emits ARMED only after authenticating and checking
    # both private mailboxes and their original parent folder and WAIT values.
    # This is also a live probe when a new runtime sees an updated Secret.
    if proof == request_value(spec, "ARMED", committed=SAFE_BOUNDARY):
        return
    if (isinstance(proof, dict) and proof.get("command") in {"PAUSED", "COMPLETE"}
            and proof.get("run_id") == RUN and proof.get("trial") == spec["trial"]):
        digest = proof.get("checkpoint_sha256")
        if isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
            return
    raise ValueError("The saved cloud runtime has not confirmed current credential access")


def launch_recovery(api):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    audit.guard()
    spec, body = binding()
    previous = inspect(api, version=EXACT_VERSION)
    if previous.get("status") != "COMPLETE" or previous.get("proof") != request_value(spec, "WAIT"):
        raise ValueError("The original exact saved v2 must be closed before a fresh runtime")
    failure = audit.read(audit.TASK / "reports/ab_a_next/live_stop_rehearsal_001/V2_FAILURE_RECONCILIATION.json")
    if (failure["version"] != EXACT_VERSION or failure["kernel_id"] != 145145744
            or failure["application_status"] != "FAILED_BEFORE_FIRST_DRIVE_MAILBOX_READ"
            or any(failure[key] is not False for key in ("stop_sent", "resume_sent", "child_start_evidence",
                                                        "archive_intent_seen", "automatic_replay"))
            or any((audit.FOLDER / name).exists() for name in ("STOP_INTENT.json", "RESUME_INTENT.json",
                                                              "LIVE_STOP_ARCHIVE_INTENT.json"))):
        raise ValueError("The original attempt cannot be replayed after work or upload")
    drive = drive_session()
    if mailbox(drive, spec, "request") != request_value(spec, "WAIT"):
        raise ValueError("A previous host command must be reconciled")
    try:
        with drive.request("GET", f"{FILES}/{spec['archive_id']}", params={"fields": "id"}):
            pass
    except requests.HTTPError as error:
        if error.response is None or error.response.status_code != 404:
            raise
    else:
        raise ValueError("The reserved archive is already present")
    folder = attempt_folder(RECOVERY_VERSION)
    intent = folder / "SAVE_INTENT.json"
    if intent.exists():
        raise ValueError("Reconcile the original v3 Save before any further submission")
    audit.write(intent, dict(run_id=RUN, trial=spec["trial"], kernel_id=145145744,
                             version=RECOVERY_VERSION, source_sha256=spec["notebook_sha256"],
                             reason="Fresh runtime reads the currently configured User Secret",
                             active_cap_seconds=390, provider_lease_seconds=480,
                             previous_version=EXACT_VERSION, previous_status=previous["status"],
                             automatic_replay=False))
    request = ApiSaveKernelRequest()
    request.id, request.slug = 145145744, REF
    request.new_title, request.text = REF.split("/")[1], body.decode("utf-8")
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_internet = True, True
    request.enable_gpu, request.enable_tpu = False, False
    request.session_timeout_seconds = spec["session_timeout_seconds"]
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    audit.guard()
    with api.build_kaggle_client() as client, single_save_transport(client):
        raw = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    saved = dict(ref=raw["ref"].removeprefix("/code/"), version=raw["versionNumber"], kernel_id=raw["kernelId"])
    audit.write(folder / "SAVE_RESPONSE.json", saved)
    if saved != {"ref": REF, "version": RECOVERY_VERSION, "kernel_id": 145145744}:
        raise ValueError("The new saved runtime has an unexpected provider identity")
    return dict(saved, status="SAVED_RECOVERY_RUNTIME")


def advance(api, *, version=EXACT_VERSION):
    observed = inspect(api, version=version)
    if observed["status"] != "RUNNING":
        return observed
    spec, _ = binding()
    drive = drive_session()
    proof = observed["proof"]
    if proof == request_value(spec, "ARMED", committed=SAFE_BOUNDARY):
        previous, command = request_value(spec, "WAIT"), request_value(spec, "STOP")
    elif proof.get("command") == "PAUSED" and proof.get("committed") == SAFE_BOUNDARY:
        digest = proof.get("checkpoint_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Expected committed checkpoint hash")
        previous = request_value(spec, "STOP")
        command = request_value(spec, "RESUME", checkpoint_sha256=digest)
    else:
        return observed
    if version == RECOVERY_VERSION:
        recovery_guard(spec, proof)
    current = mailbox(drive, spec, "request")
    intent = attempt_folder(version) / (command["command"] + "_INTENT.json")
    if intent.exists():
        if current != command:
            raise ValueError("Reconcile the pending mailbox write")
        return dict(observed, command_sent=command["command"])
    if current != previous:
        raise ValueError("Mailbox sequence differs")
    audit.guard()
    audit.write(intent, dict(command=command, proof=proof, requested_utc=datetime.now(timezone.utc).isoformat()))
    mailbox(drive, spec, "request", command)
    return dict(observed, command_sent=command["command"])


def collect(api, *, version=EXACT_VERSION):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

    observed = inspect(api, version=version)
    if observed["status"] != "COMPLETE":
        return observed
    query = ApiListKernelSessionOutputRequest()
    query.user_name, query.kernel_slug = REF.split("/")
    query.version_label = "v" + str(version)
    folder = attempt_folder(version)
    with api.build_kaggle_client() as client:
        outputs = client.kernels.kernels_api_client.list_kernel_session_output(query).files
    targets = {"LIVE_STOP_RECEIPT.json", "LIVE_STOP_FAILURE.json", "LIVE_STOP_ARCHIVE_INTENT.json"}
    compact = {}
    for item in outputs:
        if item.file_name not in targets:
            continue
        if item.file_name in compact:
            raise ValueError("Duplicate compact artifact")
        buffer = bytearray()
        try:
            with requests.get(item.url, stream=True, timeout=(15, 30)) as response:
                response.raise_for_status()
                for block in response.iter_content(4096):
                    buffer.extend(block)
                    if len(buffer) > 24 * 1024:
                        raise ValueError("Compact artifact exceeds its bound")
        except requests.RequestException:
            raise RuntimeError("Compact artifact could not be read") from None
        compact[item.file_name] = json.loads(buffer)
        audit.write(folder / item.file_name, compact[item.file_name])
    spec, _ = binding()
    receipt = compact.get("LIVE_STOP_RECEIPT.json")
    if not receipt:
        return dict(observed, failure=compact.get("LIVE_STOP_FAILURE.json"), accepted=False)
    upload, archive = receipt["uploaded"], receipt["archive"]
    intent = compact["LIVE_STOP_ARCHIVE_INTENT.json"]
    if version == RECOVERY_VERSION:
        recovery_guard(spec, observed["proof"])
    resume = audit.read(folder / "RESUME_INTENT.json")["command"]
    stop = audit.read(folder / "STOP_INTENT.json")["command"]
    digest = receipt["checkpoint_sha256"]
    if (receipt["run_id"] != RUN or receipt["trial"] != spec["trial"]
            or receipt["status"] != upload["provider_readback"] or receipt["status"] != "FULL_BYTE_SHA256_PASS"
            or receipt["automatic_replay"] is not False or receipt["exact_reference_match"] is not True
            or receipt["clean_exit"] is not True or receipt["real_native_qualified"] is not False
            or receipt["resumed_first"] != SAFE_BOUNDARY
            or stop != request_value(spec, "STOP") or resume != request_value(spec, "RESUME", checkpoint_sha256=digest)
            or intent != {"archive": archive, "file_id": spec["archive_id"]}
            or upload["file_id"] != spec["archive_id"]
            or any(upload[name] != archive[name] for name in ("name", "bytes", "sha256"))
            or observed["proof"] != request_value(spec, "COMPLETE", checkpoint_sha256=digest,
                                                  archive_file_id=spec["archive_id"])):
        raise ValueError("Rehearsal receipt does not bind the original commands and cloud archive")
    drive = drive_session()
    with drive.request("GET", f"{FILES}/{upload['file_id']}", params={
            "fields": "id,name,size,parents,shared,trashed,sha256Checksum"}) as response:
        metadata = response.json()
    if (metadata["id"] != upload["file_id"] or metadata["name"] != upload["name"]
            or metadata["size"] != str(upload["bytes"]) or metadata["parents"] != [FOLDER_ID]
            or metadata["shared"] is not False or metadata["trashed"] is not False
            or metadata.get("sha256Checksum", upload["sha256"]) != upload["sha256"]):
        raise ValueError("Drive metadata does not match the cloud byte verification")
    saved = audit.read(audit.FOLDER / "DRAFT_SAVE_RESPONSE.json")
    acceptance = dict(status="CLOUD_STOP_TRANSPORT_FIXTURE_ACCEPTED",
                      compute=dict(ref=REF, kernel_id=saved["kernel_id"], version=version,
                                   provider_status=observed["status"]),
                      receipt=receipt, local_archive_download=False, automatic_replay=False)
    audit.write(folder / "ACCEPTANCE.json", acceptance)
    return dict(status=acceptance["status"], compute=acceptance["compute"], uploaded=upload)


def watch(api, *, version=EXACT_VERSION):
    deadline = time.monotonic() + 330
    previous = None
    while time.monotonic() < deadline:
        try:
            with audit.writer():
                value = advance(api, version=version)
                if value["status"] == "COMPLETE":
                    return collect(api, version=version)
        except (OSError, ValueError, RuntimeError) as error:
            value = {"status": "OBSERVATION_UNCERTAIN", "error_type": type(error).__name__}
        identity = (value["status"], value.get("proof", {}).get("command"), value.get("command_sent"),
                    value.get("error_type"))
        if identity != previous:
            print(json.dumps(value), flush=True)
            previous = identity
        if value["status"] in {"ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}:
            return value
        time.sleep(6)
    return {"status": "OBSERVATION_WINDOW_EXPIRED", "ref": REF, "version": version, "automatic_replay": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "draft", "inspect", "advance", "collect", "watch", "launch-recovery"))
    parser.add_argument("--version", type=int, choices=(EXACT_VERSION, RECOVERY_VERSION), default=EXACT_VERSION)
    args = parser.parse_args()
    sys.path.insert(0, str(audit.PROJECT))
    try:
        if args.operation == "prepare":
            with audit.writer():
                result = prepare()
        else:
            from research.kaggle_adapter_20261024.account import authenticated_api
            if args.operation == "watch":
                result = watch(authenticated_api(), version=args.version)
            else:
                with audit.writer():
                    api = authenticated_api()
                    if args.operation == "draft":
                        result = draft(api)
                    elif args.operation == "launch-recovery":
                        result = launch_recovery(api)
                    else:
                        result = globals()[args.operation](api, version=args.version)
        print(json.dumps(result, allow_nan=False))
    except Exception as error:
        print(json.dumps({"status": "RECONCILE_SAME_REHEARSAL", "operation": args.operation,
                          "error_type": type(error).__name__, "automatic_replay": False}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
