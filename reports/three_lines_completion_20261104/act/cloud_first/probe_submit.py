"""Run one CPU-only Drive probe in the existing user-selected private notebook."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
REF = "lotus30/act-direct-google-drive-probe-20261108"
KERNEL_ID = 143349388
BASE_SHA = "50ec3fc790ccb54fc1967cc7cc621b87fbdde028c10a4b621b949c8faca7a292"
RUN = ROOT / ".runtime/act_cloud_first/drive_probe_143349388_v2"
RECEIPT = "DIRECT_DRIVE_PROBE.json"


def probe_cell():
    exporter = (ROOT / "research/act_cloud_first/drive_export.py").read_text(encoding="utf8")
    definitions = exporter[:exporter.index('\nif __name__ == "__main__":')]
    code = definitions + '''

import signal

def probe_deadline(signum, frame):
    raise TimeoutError("ACT Drive probe exceeded 180 seconds")

signal.signal(signal.SIGALRM, probe_deadline)
signal.alarm(180)
try:
    with tempfile.TemporaryDirectory(dir="/kaggle/working") as probe_tmp:
        probe_root = Path(probe_tmp)
        (probe_root / "synthetic_probe.txt").write_bytes(b"ACT Kaggle to Drive storage probe\\n")
        probe_receipt = export_directory(
            probe_root, 0, Path("/kaggle/working/DIRECT_DRIVE_PROBE.json"),
            folder_id=DEFAULT_FOLDER_ID,
        )
    print(json.dumps(probe_receipt))
finally:
    signal.alarm(0)
'''
    compile(code, "ACT Drive probe cell", "exec")
    return code


def source(api, version):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = REF.split("/")
    if version is not None:
        request.version_label = f"v{version}"
    value = sdk_read(api, "get_kernel", request)
    meta = value.metadata
    if (meta.id != KERNEL_ID or meta.ref != REF or meta.kernel_type != "script"
            or not meta.is_private or not meta.enable_internet or meta.enable_gpu or meta.enable_tpu):
        raise ValueError("Notebook identity, privacy, or CPU configuration changed")
    return meta, value.blob.source


def submit(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    if RUN.exists():
        raise FileExistsError("An attempt exists. Read back the same version.")
    meta, original = source(api, None)
    if meta.current_version_number != 1 or hashlib.sha256(original.encode()).hexdigest() != BASE_SHA:
        raise ValueError("The original version changed. Review the current notebook before saving.")
    cell = probe_cell()
    request = ApiSaveKernelRequest()
    request.slug = REF
    request.new_title = meta.title
    request.text = cell
    request.language = "python"
    request.kernel_type = "script"
    request.is_private = True
    request.enable_gpu = False
    request.enable_tpu = False
    request.enable_internet = True
    request.session_timeout_seconds = 600
    request.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL

    RUN.mkdir(parents=True)
    (RUN / "PROBE_CELL.py").write_text(cell, encoding="utf8", newline="\n")
    (RUN / "SAVE_ATTEMPT.json").write_text(json.dumps(
        dict(ref=REF, kernel_id=KERNEL_ID, from_version=1, expected_version=2, automatic_replay=False)),
        encoding="utf8")
    with api.build_kaggle_client() as client, single_save_transport(client):
        response = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    (RUN / "SAVE_RESPONSE.json").write_text(json.dumps(response), encoding="utf8")
    returned_ref = response["ref"].removeprefix("/code/").lstrip("/")
    if (response["kernelId"], response["versionNumber"], returned_ref) != (KERNEL_ID, 2, REF):
        raise RuntimeError("Save returned a different identity. Reconcile its receipt.")
    return dict(status="SAVED", ref=REF, kernel_id=KERNEL_ID, version=2)


def observe(api):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    _, saved = source(api, 2)
    expected = (RUN / "PROBE_CELL.py").read_text(encoding="utf8")
    if saved.strip() != expected.strip():
        raise ValueError("Version 2 differs from the submitted probe")
    request = ApiGetKernelSessionStatusRequest()
    request.user_name, request.kernel_slug = REF.split("/")
    request.version_label = "v2"
    status = sdk_read(api, "get_kernel_session_status", request).status.name
    if status not in {"COMPLETE", "ERROR", "CANCELLED", "CANCELED"}:
        return dict(status=status, version=2)
    api.kernels_output(f"{REF}/2", path=str(RUN), file_pattern=r"^DIRECT_DRIVE_PROBE[.]json$",
                       quiet=True)
    output = RUN / RECEIPT
    return dict(status=status, version=2, receipt=json.loads(output.read_bytes()) if output.exists() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("cell", "submit", "observe"))
    args = parser.parse_args()
    if args.action == "cell":
        print(probe_cell())
        return
    from research.kaggle_adapter_20261024.account import authenticated_api

    operation = submit if args.action == "submit" else observe
    print(json.dumps(operation(authenticated_api())))


if __name__ == "__main__":
    main()
