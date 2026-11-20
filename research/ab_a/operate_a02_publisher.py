"""Stage and verify the A02 archive publisher on its existing private notebook."""

import argparse
import hashlib
import json
from pathlib import Path

from a02_cloud_native import digest, write_json
import operate_a02_cloud as editor
import operate_a02_native_runtime as runtime


PUBLISH = runtime.ROOT / runtime.CASES[runtime.CURRENT_COMPUTE][0] / "publisher"
REF = editor.REF
KERNEL_ID = 144166156


def binding():
    folder = runtime.ROOT / runtime.CASES[runtime.CURRENT_COMPUTE][0]
    identity = runtime.read(folder / "READBACK.json")
    intent = runtime.read(folder / "SAVE_ATTEMPT.json")
    receipt = runtime.read(folder / "AB_A_COMPUTE_RECEIPT.json")
    if (identity["provider_status"] != "COMPLETE" or receipt["run_id"] != intent["spec"]["run_id"]
            or receipt["status"] != "A02_COMPUTE_ARCHIVED_AWAITING_DRIVE"):
        raise ValueError("A source-bound completed A02 computation is required")
    result_path = folder / "AB_A_NATIVE_RESULT.json"
    compact = {"name": result_path.name, **editor.proof(result_path)}
    if compact not in receipt["archive"]["files"]:
        raise ValueError("The native result hash differs from the archive manifest")
    return {"compute": identity, "spec": intent["spec"], "archive": receipt["archive"],
            "compact_result": compact}


def notebook(bound):
    root = Path(__file__).parent
    modules = {name: (root / name).read_text("utf8") for name in ("a02_cloud_native.py", "a02_cloud_publisher.py")}
    transport = runtime.PROJECT / "research/act_cloud_first/drive_export.py"
    if digest(transport) != editor.TRANSPORT_SHA:
        raise ValueError("The verified Drive transport changed")
    modules["act_drive_transport.py"] = transport.read_text("utf8")
    code = (
        "import sys,tempfile\nfrom pathlib import Path\n"
        "with tempfile.TemporaryDirectory(prefix='ab-a-publisher-src-') as folder:\n"
        f"    modules={modules!r}\n"
        "    for name,body in modules.items():\n"
        "        (Path(folder)/name).write_text(body,encoding='utf8')\n"
        "    sys.path.insert(0,folder)\n"
        "    from a02_cloud_publisher import main\n"
        f"    main({bound!r})\n"
    )
    compile(code, REF, "exec")
    return dict(nbformat=4, nbformat_minor=5,
                metadata={"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
                cells=[dict(cell_type="code", id="ab-a-native-archive-publisher", execution_count=None,
                            metadata={}, outputs=[], source=code.splitlines(True))])


def request(kind, version=None):
    req = kind()
    req.user_name, req.kernel_slug = REF.split("/")
    if version:
        req.version_label = f"v{version}"
    return req


def stage(api):
    # A pending resumable upload may not yet be visible in a Drive listing.
    if PUBLISH.exists() or (PUBLISH.parent / "ci_publisher/TRANSFER_ATTEMPT.json").exists():
        raise FileExistsError("Reconcile the existing A02 archive publisher")
    from kagglesdk.kernels.types.kernels_api_service import (ApiGetKernelRequest,
        ApiGetKernelSessionStatusRequest, ApiSaveKernelRequest, KernelExecutionType)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    bound = binding()
    current = sdk_read(api, "get_kernel", request(ApiGetKernelRequest)).metadata
    if (current.id, current.ref, current.current_version_number) != (KERNEL_ID, REF, 5):
        raise ValueError("The original A02 notebook head changed")
    status = sdk_read(api, "get_kernel_session_status", request(ApiGetKernelSessionStatusRequest, 5)).status.name
    if status != "ERROR":
        raise ValueError("The failed original A02 version must stay terminal")
    value = editor.observe(api, editor.REPAIR_RUN, 5)
    failure = runtime.read(editor.RUNS / editor.REPAIR_RUN / "v5/AB_A_NATIVE_FAILURE.json")
    if value["provider_status"] != "ERROR" or failure["stage"] != "native_probe":
        raise ValueError("The original v5 failure was not reconciled")
    mount = bound["compute"]["ref"] + "/1"
    PUBLISH.mkdir()
    write_json(PUBLISH / "notebook.ipynb", notebook(bound))
    write_json(PUBLISH / "BINDING.json", bound)
    write_json(PUBLISH / "SAVE_ATTEMPT.json", {
        "ref": REF, "kernel_id": KERNEL_ID, "from_version": 5, "expected_draft_version": 6,
        "expected_editor_version": 7, "binding": editor.proof(PUBLISH / "BINDING.json"),
        "notebook": editor.proof(PUBLISH / "notebook.ipynb"), "mount_ref": mount,
        "automatic_replay": False, "scientific_calls": 0,
    })
    req = ApiSaveKernelRequest()
    req.id, req.slug, req.new_title = KERNEL_ID, REF, current.title
    req.text = (PUBLISH / "notebook.ipynb").read_text("utf8")
    req.kernel_type, req.language, req.is_private = "notebook", "python", True
    req.enable_gpu, req.enable_tpu, req.enable_internet = False, False, True
    req.kernel_data_sources = [mount]
    req.session_timeout_seconds = 900
    req.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(req).to_dict()
    write_json(PUBLISH / "SAVE_RESPONSE.json", saved)
    if (saved["kernelId"], saved["versionNumber"], saved["ref"].removeprefix("/code/").lstrip("/")) != (
            KERNEL_ID, 6, REF):
        raise ValueError("Unexpected publisher Save. Reconcile the existing identity.")
    return saved


def observe(api):
    from kagglesdk.kernels.types.kernels_api_service import (ApiGetKernelRequest,
        ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    current = sdk_read(api, "get_kernel", request(ApiGetKernelRequest))
    meta = current.metadata
    version = meta.current_version_number
    attempt = runtime.read(PUBLISH / "SAVE_ATTEMPT.json")
    bound = runtime.read(PUBLISH / "BINDING.json")
    if (meta.id != KERNEL_ID or version not in (6, 7) or not meta.is_private or meta.enable_gpu
            or not meta.enable_internet
            or meta.kernel_data_sources not in ([attempt["mount_ref"]], [attempt["mount_ref"].rsplit("/", 1)[0]])
            or editor.code_cells(json.loads(current.blob.source)) != editor.code_cells(runtime.read(PUBLISH / "notebook.ipynb"))
            or editor.proof(PUBLISH / "BINDING.json") != attempt["binding"]):
        raise ValueError("The exact archive publisher identity differs")
    status = sdk_read(api, "get_kernel_session_status", request(ApiGetKernelSessionStatusRequest, version)).status.name
    identity = dict(ref=REF, kernel_id=KERNEL_ID, version=version, provider_status=status,
                    source_sha256=hashlib.sha256(current.blob.source.encode()).hexdigest(),
                    run_id=bound["spec"]["run_id"], automatic_replay=False)
    if version == 6:
        return {**identity, "status": "PUBLISHER_EDITOR_DRAFT_READY"}
    if status not in ("COMPLETE", "ERROR", "CANCELLED", "CANCELED"):
        return identity
    req = request(ApiListKernelSessionOutputRequest, version)
    req.page_size = 100
    with api.build_kaggle_client() as client:
        output = client.kernels.kernels_api_client.list_kernel_session_output(req)
    if output.next_page_token:
        raise ValueError("Unexpected large publisher output")
    names = {"AB_A_DRIVE_RECEIPT.json", "AB_A_NATIVE_RESULT.json",
             "AB_A_ARCHIVE_INTENT.json", "AB_A_PUBLISH_FAILURE.json"}
    bodies = {item.file_name: editor.read_compact(item.url) for item in output.files or [] if item.file_name in names}
    for name, body in bodies.items():
        target = PUBLISH / name
        if target.exists():
            if target.read_bytes() != body:
                raise ValueError("Immutable publisher evidence changed")
        else:
            with target.open("xb") as stream:
                stream.write(body)
    if status != "COMPLETE" or not {"AB_A_DRIVE_RECEIPT.json", "AB_A_NATIVE_RESULT.json"} <= bodies.keys():
        return {**identity, "status": "A02_CLOUD_PUBLICATION_NOT_ACCEPTED", "compact_names": sorted(bodies)}
    receipt = json.loads(bodies["AB_A_DRIVE_RECEIPT.json"])
    if receipt["compute"] != bound["compute"] or receipt["archive"] != bound["archive"]:
        raise ValueError("The publisher receipt is not bound to the original computation")
    accepted = editor.accept(bound["spec"], bodies, identity)
    accepted.update(compute=bound["compute"], publisher=identity)
    target = PUBLISH / "ACCEPTANCE.json"
    if not target.exists():
        write_json(target, accepted)
    return accepted


def main():
    from research.kaggle_adapter_20261024.account import authenticated_api
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("stage", "observe"))
    args = parser.parse_args()
    api = authenticated_api()
    result = stage(api) if args.operation == "stage" else observe(api)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
