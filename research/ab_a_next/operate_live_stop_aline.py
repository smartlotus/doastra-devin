"""Explicit saved-v6 credential repair for the original, unstarted A rehearsal.

The shared Secret and all old saved sources remain unchanged. This profile
retains the original run, mailbox and reserved archive identities. A bounded
single-send Save is reconciled by exact version; there is no automatic replay.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import operate_live_stop_rehearsal as core

SECRET_NAME = "DOASTRA_GDRIVE_OAUTH_JSON02FORALINE"
VERSION = 6
REVISION_PLAN = core.audit.TASK / "plans/20261112_ab_a_next/live_stop_secret_revision_006"
REVISION_REPORT = core.audit.TASK / "reports/ab_a_next/live_stop_rehearsal_001"
ORIGINAL_PLAN = core.PLAN


def cells(body):
    return ["".join(row["source"]) for row in json.loads(body)["cells"] if row["cell_type"] == "code"]


def revised_notebook(original):
    value = json.loads(original)
    code_cells = [row for row in value["cells"] if row["cell_type"] == "code"]
    if len(code_cells) != 1:
        raise ValueError("Expected the original single frozen code cell")
    code = "".join(code_cells[0]["source"])
    old = "    drive = DriveSession(load_secret())"
    new = ("    from kaggle_secrets import UserSecretsClient\n"
           f"    drive = DriveSession(json.loads(UserSecretsClient().get_secret({SECRET_NAME!r})))")
    if code.count(old) != 1 or SECRET_NAME in code:
        raise ValueError("The original credential call differs")
    code = code.replace(old, new)
    compile(code, "aline_live_stop_v6", "exec")
    code_cells[0]["source"] = code.splitlines(keepends=True)
    return (json.dumps(value, separators=(",", ":")) + "\n").encode()


def prepare(api):
    import requests
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    core.audit.guard()
    original_binding, original = core.binding()
    runtime = core.audit.FOLDER
    if any((runtime / name).exists() for name in (
            "STOP_INTENT.json", "RESUME_INTENT.json", "LIVE_STOP_ARCHIVE_INTENT.json")):
        raise ValueError("Reconcile original control work before a credential revision")
    query = ApiGetKernelRequest()
    query.user_name, query.kernel_slug = core.REF.split("/")
    saved = sdk_read(api, "get_kernel", query)
    if (saved.metadata.id != 145145744 or saved.metadata.current_version_number != 5
            or not saved.metadata.is_private or saved.metadata.enable_gpu or saved.metadata.enable_tpu
            or not saved.metadata.enable_internet or cells(saved.blob.source) != cells(original)):
        raise ValueError("Reconcile the exact original latest saved v5")
    status_query = ApiGetKernelSessionStatusRequest()
    status_query.user_name, status_query.kernel_slug = query.user_name, query.kernel_slug
    status_query.version_label = "v5"
    state = sdk_read(api, "get_kernel_session_status", status_query).status.name
    if state != "COMPLETE":
        raise ValueError("The original saved v5 is not terminal")
    listing = ApiListKernelSessionOutputRequest()
    listing.user_name, listing.kernel_slug, listing.version_label = query.user_name, query.kernel_slug, "v5"
    with api.build_kaggle_client() as client:
        files = client.kernels.kernels_api_client.list_kernel_session_output(listing).files
    expected_files = {core.RUN + "/" + name for name in
                      ("qualification_process.py", "live_stop_rehearsal.py", "drive_export.py")}
    expected_files.add("LIVE_STOP_FAILURE.json")
    actual_files = {row.file_name for row in files}
    if (len(actual_files) != len(files) or not expected_files <= actual_files
            or actual_files - expected_files - {core.RUN + "/SPEC.json"}):
        raise ValueError("Original v5 may contain completed control work; reconcile its inventory")
    item = next(row for row in files if row.file_name == "LIVE_STOP_FAILURE.json")
    with requests.get(item.url, stream=True, timeout=(15, 30)) as response:
        response.raise_for_status()
        buffer = bytearray()
        for block in response.iter_content(4096):
            buffer.extend(block)
            if len(buffer) > 24 * 1024:
                raise ValueError("Failure receipt exceeds the compact bound")
    failure = json.loads(buffer)
    if (failure.get("run_id") != core.RUN or failure.get("automatic_replay") is not False
            or failure.get("stage") not in {"secret", "live_control"}):
        raise ValueError("Original v5 did not fail before the rehearsal")
    drive = core.drive_session()
    for role in ("request", "proof"):
        if core.mailbox(drive, original_binding, role) != core.request_value(original_binding, "WAIT"):
            raise ValueError("Original mailbox has committed work")
    try:
        with drive.request("GET", f"{core.FILES}/{original_binding['archive_id']}", params={"fields": "id"}):
            pass
    except requests.HTTPError as error:
        if error.response is None or error.response.status_code != 404:
            raise
    else:
        raise ValueError("Reconcile the original reserved archive")
    body = revised_notebook(original)
    revision = dict(original_binding, manual_saved_version=VERSION,
                    notebook_sha256=hashlib.sha256(body).hexdigest(),
                    credential_secret_name=SECRET_NAME, previous_notebook_sha256=original_binding["notebook_sha256"],
                    previous_saved_version=5, source_revision="A-line-only credential lookup")
    REVISION_PLAN.mkdir(exist_ok=True)
    notebook_path = REVISION_PLAN / "notebook.ipynb"
    if notebook_path.exists():
        if notebook_path.read_bytes() != body:
            raise ValueError("Existing revision differs")
    else:
        with notebook_path.open("xb") as stream:
            stream.write(body)
    core.audit.write(REVISION_PLAN / "BINDING.json", revision)
    evidence = dict(observed_utc=datetime.now(timezone.utc).isoformat(), kernel_id=145145744,
                    version=5, provider_status=state, exact_original_code=True,
                    output_inventory=sorted(actual_files), failure=failure,
                    both_mailboxes="WAIT", reserved_archive_absent=True,
                    stop_sent=False, resume_sent=False, automatic_replay=False)
    core.audit.write(REVISION_REPORT / "V5_FAILURE_RECONCILIATION.json", evidence)
    core.audit.write(runtime / "saved_v6" / "EDITOR_SAVE_INTENT.json", dict(
        run_id=core.RUN, trial=original_binding["trial"], kernel_id=145145744,
        target_version=VERSION, source_sha256=revision["notebook_sha256"], secret_name=SECRET_NAME,
        mode="Editor Save Version / Save & Run All", provider_lease_seconds=480,
        automatic_replay=False))
    return dict(status="A_LINE_SECRET_REVISION_PREPARED", target_version=VERSION,
                secret_name=SECRET_NAME, notebook_sha256=revision["notebook_sha256"])


def configure(version=VERSION):
    """Select this explicit profile inside its own CLI process only."""
    if version not in (6, 7):
        raise ValueError("Only the recorded API v6 and editor v7 are supported")
    core.PLAN = REVISION_PLAN
    core.EXACT_VERSION = version
    core.RECOVERY_VERSION = -1

    def attempt_folder(requested):
        if requested != version:
            raise ValueError("This profile accepts only its selected exact version")
        folder = core.audit.FOLDER / f"saved_v{version}"
        folder.mkdir(exist_ok=True)
        return folder

    core.attempt_folder = attempt_folder


def prepare_editor(api):
    """Allow one editor successor after the API attempt failed at Secret get."""
    core.audit.guard()
    configure(VERSION)
    observed = core.collect(api, version=VERSION)
    spec, _ = core.binding()
    expected = dict(run_id=core.RUN, automatic_replay=False, error_type="ConnectionError", stage="secret")
    if (observed.get("status") != "COMPLETE" or observed.get("failure") != expected
            or observed.get("accepted") is not False
            or observed.get("proof") != core.request_value(spec, "WAIT")
            or core.mailbox(core.drive_session(), spec, "request") != core.request_value(spec, "WAIT")):
        raise ValueError("Reconcile the terminal API version before an editor Save")
    if any((core.audit.FOLDER / "saved_v6" / name).exists()
           for name in ("STOP_INTENT.json", "RESUME_INTENT.json", "LIVE_STOP_ARCHIVE_INTENT.json")):
        raise ValueError("The API version contains committed work")
    folder = core.audit.FOLDER / "saved_v7"
    folder.mkdir(exist_ok=True)
    core.audit.write(folder / "EDITOR_SAVE_INTENT.json", dict(
        run_id=core.RUN, trial=spec["trial"], kernel_id=145145744, target_version=7,
        source_sha256=spec["notebook_sha256"], secret_name=SECRET_NAME,
        previous_version=6, previous_failure=expected,
        mode="Editor Save Version / Save & Run All", provider_lease_seconds=480,
        active_cap_seconds=390, automatic_replay=False))
    core.audit.write(REVISION_REPORT / "V6_API_SECRET_FAILURE.json", observed)
    return dict(status="EDITOR_SUCCESSOR_PREPARED", target_version=7,
                notebook_sha256=spec["notebook_sha256"], secret_name=SECRET_NAME)


def launch(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    core.audit.guard()
    # Still in the original profile: verify the last original source before
    # selecting the independently pinned, credential-only source revision.
    previous = core.inspect(api, version=5)
    old_spec, _ = core.binding()
    if (previous.get("status") != "COMPLETE"
            or previous.get("proof") != core.request_value(old_spec, "WAIT")
            or core.mailbox(core.drive_session(), old_spec, "request") != core.request_value(old_spec, "WAIT")):
        raise ValueError("Reconcile the terminal original v5 and untouched mailboxes")
    configure()
    spec, body = core.binding()
    folder = core.attempt_folder(VERSION)
    intent = folder / "API_SAVE_INTENT.json"
    if intent.exists():
        raise ValueError("Reconcile the original v6 Save; never submit it again")
    core.audit.write(intent, dict(run_id=core.RUN, trial=spec["trial"], kernel_id=145145744,
                                 target_version=VERSION, source_sha256=spec["notebook_sha256"],
                                 secret_name=SECRET_NAME, mode="SAVE_AND_RUN_ALL",
                                 provider_lease_seconds=480, active_cap_seconds=390,
                                 secret_access_requires_live_proof=True,
                                 prepared_editor_intent_was_not_sent=True, automatic_replay=False))
    request = ApiSaveKernelRequest()
    request.id, request.slug, request.new_title = 145145744, core.REF, core.REF.split("/")[1]
    request.text = body.decode("utf-8")
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_internet = True, True
    request.enable_gpu, request.enable_tpu = False, False
    request.session_timeout_seconds = 480
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    core.audit.guard()
    with api.build_kaggle_client() as client, single_save_transport(client):
        raw = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    saved = dict(ref=raw["ref"].removeprefix("/code/"), version=raw["versionNumber"], kernel_id=raw["kernelId"])
    core.audit.write(folder / "SAVE_RESPONSE.json", saved)
    if saved != dict(ref=core.REF, version=VERSION, kernel_id=145145744):
        raise ValueError("Returned source revision identity differs")
    return dict(saved, status="A_LINE_SECRET_REVISION_SAVED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "launch", "prepare-editor", "inspect", "advance", "watch", "collect"))
    parser.add_argument("--version", type=int, choices=(6, 7), default=6)
    args = parser.parse_args()
    sys.path.insert(0, str(core.audit.PROJECT))
    from research.kaggle_adapter_20261024.account import authenticated_api
    api = authenticated_api()
    try:
        if args.operation == "prepare":
            (core.audit.FOLDER / "saved_v6").mkdir(exist_ok=True)
            with core.audit.writer():
                result = prepare(api)
        elif args.operation == "launch":
            with core.audit.writer():
                result = launch(api)
        elif args.operation == "prepare-editor":
            with core.audit.writer():
                result = prepare_editor(api)
        else:
            configure(args.version)
            if args.operation == "watch":
                result = core.watch(api, version=args.version)
            else:
                with core.audit.writer():
                    result = getattr(core, args.operation)(api, version=args.version)
        print(json.dumps(result, allow_nan=False))
    except Exception as error:
        print(json.dumps(dict(status="RECONCILE_SAME_REHEARSAL", operation=args.operation,
                              error_type=type(error).__name__, automatic_replay=False)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
