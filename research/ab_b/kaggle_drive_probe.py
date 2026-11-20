"""Prepare a private Kaggle CPU draft to qualify renewable B-line Drive access."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import inspect
import io
import json
from pathlib import Path
import signal
import sys
import tarfile
import tempfile

from cloud_preflight import proof, read, write
from drive_relay import DRIVE_TRANSPORT_SHA


REF = "lotus30/doastra-ab-b-b02a-drive-probe-20261110-001"
FOLDER = Path(".runtime/ab_b_local_20261110/b02a_drive_probe_001")
PARENT = Path(".runtime/ab_b_local_20261110/cloud_native_001")
RESULT = "AB_B_DRIVE_PROBE_RESULT.json"


def test_archive():
    data = b"doastra AB-B B02a cloud Drive route probe 20261110-001\n"
    tar = io.BytesIO()
    with tarfile.open(fileobj=tar, mode="w", format=tarfile.USTAR_FORMAT) as stream:
        member = tarfile.TarInfo("PROBE.txt")
        member.size = len(data)
        stream.addfile(member, io.BytesIO(data))
    return tar.getvalue()


def cloud_probe(spec):
    def deadline(*_):
        raise TimeoutError("B02a Drive probe deadline")

    stage = "secret"
    reserved = None
    result = dict(probe_id=spec["probe_id"], status="B02A_KAGGLE_DRIVE_PROBE_NOT_CONFIRMED",
                  scientific_calls=0, automatic_replay=False)
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(180)
    try:
        session = drive.DriveSession(drive.load_secret())
        session.access_token = ""
        folder = spec["folder_id"]
        stage = "refresh_and_private_folder"
        with session.request("GET", f"{worker.DRIVE_FILES}/{folder}",
                             params={"fields": "id,name,mimeType,trashed,shared,capabilities(canAddChildren)"}) as response:
            metadata = response.json()
        worker.require((metadata.get("id"), metadata.get("name"), metadata.get("mimeType"),
                        metadata.get("trashed"), metadata.get("shared"),
                        metadata.get("capabilities", {}).get("canAddChildren")) ==
                       (folder, spec["folder_name"], "application/vnd.google-apps.folder", False, False, True),
                       "probe_private_destination_differs")
        stage = "known_B01_object"
        parent = spec["B01_object"]
        with session.request("GET", f"{worker.DRIVE_FILES}/{parent['file_id']}",
                             params={"fields": "id,name,parents,size,sha256Checksum,trashed,shared"}) as response:
            metadata = response.json()
        worker.require((metadata.get("id"), metadata.get("name"), metadata.get("parents"), metadata.get("size"),
                        metadata.get("sha256Checksum"), metadata.get("trashed"), metadata.get("shared")) ==
                       (parent["file_id"], parent["name"], [folder], str(parent["bytes"]),
                        parent["sha256"], False, False), "probe_known_B01_object_differs")
        archive = spec["archive"]
        stage = "exact_probe_absence"
        with session.request("GET", worker.DRIVE_FILES, params={
                "fields": "files(id),nextPageToken",
                "q": f"'{folder}' in parents and trashed=false and name='{archive['name']}'"}) as response:
            prior = response.json()
        worker.require(prior.get("files") == [] and not prior.get("nextPageToken"),
                       "probe_object_already_exists")
        stage = "reserve"
        with session.request("GET", f"{worker.DRIVE_FILES}/generateIds",
                             params={"count": 1, "space": "drive"}) as response:
            reserved, = response.json()["ids"]
        worker.require_file_id(spec, reserved)
        print(f"AB_B_PROBE_RESERVED {reserved}", flush=True)
        stage = "resumable_upload"
        data = test_archive()
        worker.require((len(data), sha256(data).hexdigest()) == (archive["bytes"], archive["sha256"]),
                       "probe_local_bytes_differ")
        with session.request("POST", f"https://{worker.DRIVE_HOST}/upload/drive/v3/files",
                params={"uploadType": "resumable", "fields": "id"},
                headers={"X-Upload-Content-Length": str(len(data)), "X-Upload-Content-Type": worker.ARCHIVE_TYPE},
                json={"id": reserved, "name": archive["name"], "parents": [folder],
                      "appProperties": {"doastra_line": "ab_b", "probe_id": spec["probe_id"],
                                        "sha256": archive["sha256"]}}) as response:
            upload_url = response.headers.get("Location")
        worker.validate_upload(upload_url)
        transport = dict(archive=archive, drive_file_id=reserved, folder_id=folder,
                         drive_access_token=session.access_token, drive_expiry_epoch=session.expiry,
                         upload_url=upload_url)
        opener = worker.build_opener(worker.NoRedirect())
        with tempfile.TemporaryDirectory(prefix="ab-b-drive-probe-") as temporary:
            path = Path(temporary) / "synthetic.tar"
            path.write_bytes(data)
            worker.upload_archive(opener, transport, path)
        stage = "full_drive_readback"
        worker.readback(opener, transport)
        result.update(status="B02A_KAGGLE_DRIVE_PROBE_PASS", folder_id=folder,
                      B01_object_sha256=parent["sha256"], uploaded=dict(archive, file_id=reserved),
                      provider_readback="FULL_BYTE_SHA256_PASS")
    except Exception as error:
        result.update(stage=stage, error_type=type(error).__name__, reserved_file_id=reserved)
    finally:
        signal.alarm(0)
    with (Path("/kaggle/working") / spec["result_name"]).open("x", encoding="utf8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    print(result["status"], flush=True)


def prepare(project, target):
    parent = project / PARENT
    accepted, binding = read(parent / "ACCEPTANCE.json"), read(parent / "DRIVE_BINDING.json")
    publication = accepted["publication"]
    if (accepted["status"] != "B01_NATIVE_QUALIFICATION_ACCEPTED"
            or publication["uploaded"]["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or publication["folder_id"] != binding["folder_id"] or not publication["independent_metadata_job"]):
        raise ValueError("exact private B01 acceptance required")
    path = project / "research/act_cloud_first/drive_export.py"
    if proof(path)["sha256"] != DRIVE_TRANSPORT_SHA:
        raise ValueError("the verified Drive OAuth transport changed")
    worker = Path(__file__).with_name("drive_relay_worker.py")
    data = test_archive()
    digest = sha256(data).hexdigest()
    spec = dict(probe_id="ab-b-b02a-drive-probe-20261110-001", folder_id=binding["folder_id"],
                folder_name=binding["name"], B01_object=publication["uploaded"], result_name=RESULT,
                archive=dict(name=f"doastra_ab_b_b02a_drive_probe_20261110_001_{digest[:16]}.tar",
                             bytes=len(data), sha256=digest))
    code = ("from hashlib import sha256\nimport io, json, signal, tarfile, tempfile, types\nfrom pathlib import Path\n"
            + "drive = types.ModuleType('doastra_verified_drive')\n"
            + f"exec(compile({path.read_text(encoding='utf8')!r}, 'verified_drive.py', 'exec'), drive.__dict__)\n"
            + "worker = types.ModuleType('doastra_b_transfer_worker')\n"
            + f"exec(compile({worker.read_text(encoding='utf8')!r}, 'transfer_worker.py', 'exec'), worker.__dict__)\n"
            + inspect.getsource(test_archive) + "\n" + inspect.getsource(cloud_probe)
            + f"\ncloud_probe({spec!r})\n")
    compile(code, "kaggle-b02a-drive-probe", "exec")
    target.mkdir(exist_ok=False)
    notebook = target / "notebook.ipynb"
    write(notebook, dict(nbformat=4, nbformat_minor=5,
                         metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                         cells=[dict(cell_type="code", id="ab-b-drive-probe", execution_count=None,
                                     metadata={}, outputs=[], source=code.splitlines(True))]))
    frozen = dict(ref=REF, spec=spec, notebook=proof(notebook), B01_acceptance=proof(parent / "ACCEPTANCE.json"),
                  drive_source=proof(path), worker_source=proof(worker), automatic_replay=False)
    write(target / "FREEZE.json", frozen)
    return frozen


def save_draft(project, target):
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType

    if any(p.exists() for p in (project / "STOP", target / "STOP", target / "SAVE_ATTEMPT.json")):
        raise RuntimeError("STOP or existing probe Save intent")
    freeze = read(target / "FREEZE.json")
    notebook = target / "notebook.ipynb"
    if (freeze["ref"] != REF or freeze["notebook"] != proof(notebook)
            or freeze["B01_acceptance"] != proof(project / PARENT / "ACCEPTANCE.json")):
        raise ValueError("probe draft or accepted source changed")
    api = authenticated_api()
    absence = targeted_absence(api, REF, {"ref": "lotus30/doastra-ab-b-so100-native-20261110-001"})
    request = ApiSaveKernelRequest()
    request.slug, request.new_title = REF, REF.split("/")[1]
    request.text = notebook.read_text(encoding="utf8")
    request.language, request.kernel_type, request.is_private = "python", "notebook", True
    request.enable_gpu, request.enable_tpu, request.enable_internet = False, False, True
    request.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    request.session_timeout_seconds = 600
    write(target / "SAVE_ATTEMPT.json", dict(ref=REF, notebook=freeze["notebook"], absence=absence,
                                             observed_at=datetime.now(timezone.utc).isoformat(),
                                             requested_execution="QUICK_SAVE", automatic_replay=False))
    with api.build_kaggle_client() as client, single_save_transport(client):
        response = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    write(target / "SAVE_RESPONSE.json", response)
    if response["ref"].removeprefix("/code/").lstrip("/") != REF or response["versionNumber"] != 1:
        raise ValueError("reconcile exact Kaggle probe draft")
    return {key: response[key] for key in ("ref", "kernelId", "versionNumber")}


def observe(target):
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest,
    )
    from research.kaggle_adapter_20261024.account import authenticated_api
    import drive_relay_worker as worker

    frozen, saved = read(target / "FREEZE.json"), read(target / "SAVE_RESPONSE.json")
    notebook = target / "notebook.ipynb"
    if proof(notebook) != frozen["notebook"]:
        raise ValueError("frozen probe notebook changed")
    api = authenticated_api()

    def request(kind):
        value = kind()
        value.user_name, value.kernel_slug = REF.split("/")
        return value

    def cells(value):
        return ["".join(cell["source"]) for cell in value["cells"] if cell["cell_type"] == "code"]

    with api.build_kaggle_client() as client:
        kernel = client.kernels.kernels_api_client
        result = kernel.get_kernel(request(ApiGetKernelRequest))
        meta = result.metadata
        version = meta.current_version_number
        if ((meta.ref, meta.id, meta.is_private, meta.enable_gpu, meta.enable_internet) !=
                (REF, saved["kernelId"], True, False, True) or version not in (1, 2)
                or cells(json.loads(result.blob.source)) != cells(read(notebook))):
            raise ValueError("Kaggle probe notebook identity, source, version or privacy changed")
        identity = dict(ref=REF, kernel_id=meta.id, version=version, automatic_replay=False)
        if version == 1:
            return dict(identity, status="B02A_KAGGLE_DRIVE_PROBE_DRAFT_WAITING_FOR_EDITOR")
        state = kernel.get_kernel_session_status(request(ApiGetKernelSessionStatusRequest)).status.name
        if state != "COMPLETE":
            return dict(identity, status=state)
        query = request(ApiListKernelSessionOutputRequest)
        query.page_size = 20
        listing = kernel.list_kernel_session_output(query)
        after = kernel.get_kernel(request(ApiGetKernelRequest))
        if (after.metadata.id, after.metadata.current_version_number, after.blob.source) != (
                meta.id, version, result.blob.source) or listing.next_page_token:
            raise ValueError("exact probe version changed during output observation")
    entries = [item for item in listing.files if item.file_name == RESULT]
    item, = entries
    with worker.source_response(worker.build_opener(worker.NoRedirect()), item.url) as response:
        worker.require(response.status == 200, "probe compact readback failed")
        body = response.read(16 * 1024 + 1)
    worker.require(0 < len(body) <= 16 * 1024, "probe compact result outside local cap")
    compact = json.loads(body)
    spec = frozen["spec"]
    if (compact.get("probe_id"), compact.get("scientific_calls"), compact.get("automatic_replay")) != (
            spec["probe_id"], 0, False):
        raise ValueError("probe compact result identity changed")
    if compact["status"] == "B02A_KAGGLE_DRIVE_PROBE_PASS":
        uploaded = compact["uploaded"]
        if (compact["folder_id"], compact["B01_object_sha256"], compact["provider_readback"],
                {k: uploaded[k] for k in spec["archive"]}) != (
                spec["folder_id"], spec["B01_object"]["sha256"], "FULL_BYTE_SHA256_PASS", spec["archive"]):
            raise ValueError("cloud Drive probe receipt differs from its exact archive and destination")
        worker.require_file_id(spec, uploaded["file_id"])
    from drive_relay import write_json
    observed = dict(identity, provider_status=state, **compact)
    write_json(target / "PROBE_TERMINAL.json", observed)
    return observed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "save-draft", "observe"))
    parser.add_argument("--project-root", required=True, type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    sys.path.insert(0, str(project))
    try:
        if args.operation == "observe":
            result = observe(project / FOLDER)
        else:
            action = prepare if args.operation == "prepare" else save_draft
            result = action(project, project / FOLDER)
        print(json.dumps(result, indent=2))
    except Exception as error:
        raise SystemExit(f"B02a Kaggle Drive probe stopped ({type(error).__name__}). Reconcile the exact draft.") from None


if __name__ == "__main__":
    main()
