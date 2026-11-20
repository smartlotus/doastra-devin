"""Run the frozen cloud FTE comparison once and accept its durable archive."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import a02_ci_transfer as transfer
import operate_a02_ci_publish as publisher
import operate_a02_native_runtime as runtime
from a02_cloud_native import write_json
from a02_fte_parity import ACTION_ATOL_M, FEATURE_ATOL, WINDOWS
from freeze_a02_fte_parity import REF, RUN_ID


FOLDER = runtime.ROOT / RUN_ID
PUBLISH = FOLDER / "ci_publisher"
RESULT = "AB_A_FTE_PARITY.json"
RECEIPT = "AB_A_FTE_ARCHIVE_RECEIPT.json"
NAMES = {RESULT, RECEIPT}
MEMBERS = {RESULT, "ATTEMPT.json", "encoder.safetensors", "fte_parity_trace.npz"}
DESTINATION = "1XWBGBjWPqo_SyZlBAwtydT64SkxUn4am"


def immutable(path, value):
    if path.exists():
        if runtime.read(path) != value:
            raise ValueError(f"Immutable evidence changed: {path.name}")
    else:
        write_json(path, value)


def freeze():
    value = runtime.read(FOLDER / "FREEZE.json")
    if (value["ref"] != REF or value["spec"]["run_id"] != RUN_ID
            or value["notebook"] != runtime.original.proof(FOLDER / "notebook.ipynb")
            or value["enable_gpu"] or value["enable_internet"] or value["automatic_replay"] is not False):
        raise ValueError("The immutable CPU FTE freeze differs")
    return value


def request(kind):
    req = kind()
    req.user_name, req.kernel_slug, req.version_label = *REF.split("/"), "v1"
    return req


def destination():
    drive = publisher.drive_session()
    base = "https://www.googleapis.com/drive/v3/files"
    with drive.request("GET", f"{base}/{DESTINATION}", params={
            "fields": "id,trashed,capabilities(canAddChildren)"}) as response:
        meta = response.json()
    if (meta["id"] != DESTINATION or meta["trashed"] or not meta["capabilities"]["canAddChildren"]):
        raise ValueError("The configured A-line Drive folder is unavailable")
    with drive.request("GET", base, params={"fields": "files(id),nextPageToken", "q":
            f"'{DESTINATION}' in parents and trashed=false and "
            f"appProperties has {{ key='run_id' and value='{RUN_ID}' }}"}) as response:
        prior = response.json()
    if prior.get("files") or prior.get("nextPageToken"):
        raise FileExistsError("Reconcile the same FTE Drive object")
    return {"folder_id": DESTINATION, "status": "WRITABLE_NO_SAME_RUN_OBJECT",
            "observed_utc": datetime.now(timezone.utc).isoformat()}


def launch(api, source_commit):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    publisher.allowed(PUBLISH)
    frozen = freeze()
    if (FOLDER / "SAVE_ATTEMPT.json").exists():
        raise FileExistsError("Reconcile the saved FTE run; never repeat Save automatically")
    # The exact cloud publisher is available before any scientific work starts.
    for path in (publisher.WORKER, publisher.WORKFLOW):
        publisher.command("git", "cat-file", "-e", f"{source_commit}:{path}")
    if publisher.command("git", "rev-parse", f"{source_commit}:{publisher.WORKER}") != publisher.command(
            "git", "hash-object", str(runtime.TASK / publisher.WORKER)):
        raise ValueError("FTE publisher source differs from its reviewed commit")
    for source in frozen["dataset_sources"]:
        ref, version = source.rsplit("/", 1)
        if metadata(api, ref) != {"private": True, "version": int(version)}:
            raise ValueError("A frozen cloud dataset changed")
    absence = targeted_absence(api, REF, {"ref": frozen["spec"]["expected_compute"]["ref"]})
    intent = {"freeze": runtime.original.proof(FOLDER / "FREEZE.json"), "ref": REF,
              "publisher_commit": source_commit, "member_names": sorted(MEMBERS),
              "destination": destination(), "absence": absence,
              "authorization": "USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
              "session_timeout_seconds": 2400, "automatic_replay": False}
    immutable(FOLDER / "SAVE_ATTEMPT.json", intent)
    req = ApiSaveKernelRequest()
    req.slug, req.new_title = REF, REF.split("/")[1]
    req.text = (FOLDER / "notebook.ipynb").read_text("utf8")
    req.language, req.kernel_type, req.is_private = "python", "notebook", True
    req.enable_gpu, req.enable_tpu, req.enable_internet = False, False, False
    req.dataset_data_sources = frozen["dataset_sources"]
    req.kernel_data_sources = frozen["kernel_sources"]
    req.session_timeout_seconds = intent["session_timeout_seconds"]
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    publisher.allowed(PUBLISH)
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(req).to_dict()
    immutable(FOLDER / "SAVE_RESPONSE.json", saved)
    if saved["versionNumber"] != 1 or saved["ref"].removeprefix("/code/").lstrip("/") != REF:
        raise ValueError("Reconcile the unexpected FTE Save response")
    return saved


def validate_result(result, spec):
    expected = {"run_id": RUN_ID, "status": "A02_FTE_SERVING_PARITY_PASS_ENGINEERING_ONLY",
                "device": "cpu", "conditioning_forwards": 8, "head_forwards": 16,
                "model_constructions": 1, "encoder_constructions": 1, "denoising_queries": 0,
                "native_controls": 0, "resets": 0, "optimizer_steps": 0, "rng_unchanged": True,
                "compute": spec["accepted_compute"]["compute"],
                "input_archive": spec["accepted_compute"]["archive"],
                "runtime_sources": spec["runtime_sources"], "head_manifest": spec["head_manifest"],
                "automatic_replay": False, "a03_open": False, "torch": spec["versions"]["torch"]}
    if any(result.get(key) != value for key, value in expected.items()):
        raise ValueError("FTE results differ from the frozen scope")
    rows = result["rows"]
    if len(rows) != 4 or [row["window"] for row in rows] != list(map(list, WINDOWS)):
        raise ValueError("FTE window order differs")
    for row in rows:
        errors = row["action_max_abs_m"]
        if (set(errors) != {"6101", "6102"} or not 0 <= row["feature_max_abs"] <= FEATURE_ATOL
                or any(not 0 <= value <= ACTION_ATOL_M for value in errors.values())):
            raise ValueError("FTE parity exceeded the frozen tolerance")


def observe(api):
    from kagglesdk.kernels.types.kernels_api_service import (ApiGetKernelRequest,
        ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    frozen = freeze()
    saved = runtime.read(FOLDER / "SAVE_RESPONSE.json")
    actual = sdk_read(api, "get_kernel", request(ApiGetKernelRequest))
    meta = actual.metadata
    if ((meta.id, meta.ref, meta.current_version_number) != (saved["kernelId"], REF, 1)
            or not meta.is_private or meta.enable_gpu or meta.enable_internet
            or runtime.original.code_cells(json.loads(actual.blob.source)) !=
            runtime.original.code_cells(runtime.read(FOLDER / "notebook.ipynb"))):
        raise ValueError("FTE cloud source or runtime identity differs")
    status = sdk_read(api, "get_kernel_session_status", request(ApiGetKernelSessionStatusRequest)).status.name
    result = dict(ref=REF, kernel_id=meta.id, version=1, provider_status=status, run_id=RUN_ID,
                  source_sha256=hashlib.sha256(actual.blob.source.encode()).hexdigest(), automatic_replay=False)
    if status not in runtime.TERMINAL:
        return result
    req = request(ApiListKernelSessionOutputRequest)
    req.page_size = 100
    with api.build_kaggle_client() as client:
        output = client.kernels.kernels_api_client.list_kernel_session_output(req)
    if output.next_page_token:
        raise ValueError("Unexpected FTE output inventory")
    entries = {entry.file_name: entry for entry in output.files or []}
    for name in NAMES & entries.keys():
        body = runtime.original.read_compact(entries[name].url)
        path = FOLDER / name
        if path.exists() and path.read_bytes() != body:
            raise ValueError("Immutable FTE output changed")
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(body)
    result["compact_names"] = sorted(NAMES & entries.keys())
    if status == "COMPLETE":
        receipt = runtime.read(FOLDER / RECEIPT)
        archive = receipt["archive"]
        validate_result(runtime.read(FOLDER / RESULT), frozen["spec"])
        if (receipt["run_id"] != RUN_ID or receipt["automatic_replay"] is not False
                or receipt["status"] != "FTE_SERVING_COMPUTED_AWAITING_DRIVE"
                or {row["name"] for row in archive["files"]} != MEMBERS or archive["name"] not in entries):
            raise ValueError("The distinct FTE archive is missing or differs")
        location = FOLDER / "ARCHIVE_LOCATION.private.json"
        if location.exists():
            prior = runtime.read(location)
            if prior["identity"] != result or prior["archive"] != archive:
                raise ValueError("The original FTE archive binding changed")
        else:
            immutable(location, {"identity": result, "archive": archive, "url": entries[archive["name"]].url})
        result["archive"] = {key: archive[key] for key in ("name", "bytes", "sha256")}
    else:
        logs = (output.log or "[]").encode()
        if len(logs) > 256 * 1024:
            raise ValueError("Failure log exceeds compact bound")
        immutable(FOLDER / "TERMINAL_LOG.json", json.loads(logs))
        result.update(log_sha256=hashlib.sha256(logs).hexdigest(), output_file_count=len(entries))
    immutable(FOLDER / "READBACK.json", result)
    return result


def binding():
    frozen = freeze()
    compute = runtime.read(FOLDER / "READBACK.json")
    receipt = runtime.read(FOLDER / RECEIPT)
    raw = (FOLDER / RESULT).read_bytes()
    validate_result(json.loads(raw), frozen["spec"])
    compact = dict(name=RESULT, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    if (compute["provider_status"] != "COMPLETE" or compute["run_id"] != RUN_ID
            or compute["archive"] != {key: receipt["archive"][key] for key in ("name", "bytes", "sha256")}
            or compact not in receipt["archive"]["files"]):
        raise ValueError("The FTE cloud result is not bound to its archive")
    return dict(compute=compute, spec={**frozen["spec"], "folder_id": DESTINATION},
                archive=receipt["archive"], compact_result=compact)


def accept(spec, bodies, identity):
    bound = binding()
    receipt = json.loads(bodies["AB_A_DRIVE_RECEIPT.json"])
    result = json.loads(bodies[RESULT])
    validate_result(result, spec)
    archive, uploaded = receipt["archive"], receipt["uploaded"]
    if (receipt["schema"] != "cloud-direct-write-v1" or receipt["run_id"] != RUN_ID
            or receipt["folder_id"] != DESTINATION or receipt["status"] != "FULL_BYTE_SHA256_PASS"
            or receipt["automatic_replay"] is not False or receipt["scientific_calls"] != 0
            or receipt["compute"] != bound["compute"] or archive != bound["archive"]
            or receipt["compact_results"] != [bound["compact_result"]]
            or uploaded["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or uploaded["file_id"] != receipt["intended_file_id"]
            or any(uploaded[key] != archive[key] for key in ("name", "bytes", "sha256"))):
        raise ValueError("FTE full-byte Drive receipt failed")
    encoder, = [row for row in archive["files"] if row["name"] == "encoder.safetensors"]
    if result["encoder"] != {key: encoder[key] for key in ("bytes", "sha256")}:
        raise ValueError("The derived encoder proof differs")
    drive = publisher.drive_session()
    with drive.request("GET", f"https://www.googleapis.com/drive/v3/files/{uploaded['file_id']}",
            params={"fields": "id,name,size,sha256Checksum,parents,trashed"}) as response:
        current = response.json()
    if (current["id"] != uploaded["file_id"] or current["name"] != archive["name"]
            or int(current["size"]) != archive["bytes"] or current["sha256Checksum"] != archive["sha256"]
            or current["parents"] != [DESTINATION] or current["trashed"]):
        raise ValueError("Independent Drive metadata differs")
    return {**identity, "status": result["status"], "archive": uploaded, "result": result,
            "provider_mutations": 0, "automatic_replay": False, "a03_open": False,
            "observed_utc": datetime.now(timezone.utc).isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("launch", "observe", "publish", "accept"))
    parser.add_argument("--source-commit")
    args = parser.parse_args()
    with publisher.writer(PUBLISH):
        if args.operation in {"launch", "observe"}:
            from research.kaggle_adapter_20261024.account import authenticated_api
            api = authenticated_api()
            value = launch(api, args.source_commit or "") if args.operation == "launch" else observe(api)
        elif args.operation == "publish":
            value = publisher.dispatch(args.source_commit or "", folder=PUBLISH, bound=binding())
        else:
            value = publisher.observe(folder=PUBLISH, bound=binding(), accept=accept, compact_name=RESULT)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit(f"FTE operation stopped: {type(error).__name__}; reconcile the saved run identity") from None
