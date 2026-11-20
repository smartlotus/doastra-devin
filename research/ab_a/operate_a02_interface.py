"""Operate the frozen A02 interface check and preserve durable failed results."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import PurePosixPath
import re

import operate_a02_ci_publish as publisher
import operate_a02_native_runtime as runtime
from a02_cloud_native import write_json
from freeze_a02_interface import REF, RUN_ID


FOLDER = runtime.ROOT / RUN_ID
PUBLISH = FOLDER / "ci_publisher"
RESULT = "AB_A_INTERFACE_RESULT.json"
RECEIPT = "AB_A_INTERFACE_ARCHIVE_RECEIPT.json"
NAMES = {RESULT, RECEIPT}
PASS = "A02_NATIVE_INTERFACE_PASS_ENGINEERING_ONLY"
MAX_BYTES = 128 * 1024**2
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
            or value["enable_gpu"] or not value["enable_internet"]
            or value["automatic_replay"] is not False):
        raise ValueError("The immutable interface qualification freeze differs")
    spec = dict(value["spec"])
    binding_sha = spec.pop("binding")
    actual = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if binding_sha != actual:
        raise ValueError("Interface frozen specification binding differs")
    return value


def request(kind):
    req = kind()
    req.user_name, req.kernel_slug, req.version_label = *REF.split("/"), "v1"
    return req


def destination():
    drive = publisher.drive_session()
    base = "https://www.googleapis.com/drive/v3/files"
    with drive.request("GET", f"{base}/{DESTINATION}", params={"fields": "id,trashed,capabilities(canAddChildren)"}) as response:
        meta = response.json()
    if (meta["id"] != DESTINATION or meta["trashed"] or not meta["capabilities"]["canAddChildren"]):
        raise ValueError("The configured A-line Drive folder is unavailable")
    with drive.request("GET", base, params={"fields": "files(id),nextPageToken", "q":
            f"'{DESTINATION}' in parents and trashed=false and appProperties has {{ key='run_id' and value='{RUN_ID}' }}"}) as response:
        prior = response.json()
    if prior.get("files") or prior.get("nextPageToken"):
        raise FileExistsError("Reconcile the same interface qualification Drive object")
    return {"folder_id": DESTINATION, "status": "WRITABLE_NO_SAME_RUN_OBJECT",
            "observed_utc": datetime.now(timezone.utc).isoformat()}


def launch(api, source_commit):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    frozen = freeze()
    publisher.allowed(PUBLISH)
    if (FOLDER / "SAVE_ATTEMPT.json").exists():
        raise FileExistsError("Reconcile the interface qualification Save")
    for path in (publisher.WORKER, publisher.WORKFLOW):
        publisher.command("git", "cat-file", "-e", f"{source_commit}:{path}")
    if publisher.command("git", "rev-parse", f"{source_commit}:{publisher.WORKER}") != publisher.command(
            "git", "hash-object", str(runtime.TASK / publisher.WORKER)):
        raise ValueError("Native publisher source differs from its reviewed commit")
    for source in frozen["dataset_sources"]:
        ref, version = source.rsplit("/", 1)
        if metadata(api, ref) != {"private": True, "version": int(version)}:
            raise ValueError("A frozen native dataset changed")
    absence = targeted_absence(api, REF, {"ref": "lotus30/doastra-ab-a-a02-native-compute-20261110-006"})
    intent = {"freeze": runtime.original.proof(FOLDER / "FREEZE.json"), "ref": REF,
              "publisher_commit": source_commit, "dynamic_manifest": {"max_files": 128, "max_bytes": MAX_BYTES},
              "destination": destination(), "absence": absence,
              "authorization": "USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
              "session_timeout_seconds": 3600, "automatic_replay": False}
    immutable(FOLDER / "SAVE_ATTEMPT.json", intent)
    req = ApiSaveKernelRequest()
    req.slug, req.new_title = REF, REF.split("/")[1]
    req.text = (FOLDER / "notebook.ipynb").read_text("utf8")
    req.language, req.kernel_type, req.is_private = "python", "notebook", True
    req.enable_gpu, req.enable_tpu, req.enable_internet = False, False, True
    req.dataset_data_sources = frozen["dataset_sources"]
    req.kernel_data_sources = frozen["kernel_sources"]
    req.session_timeout_seconds = intent["session_timeout_seconds"]
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    publisher.allowed(PUBLISH)
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(req).to_dict()
    immutable(FOLDER / "SAVE_RESPONSE.json", saved)
    if saved["versionNumber"] != 1 or saved["ref"].removeprefix("/code/").lstrip("/") != REF:
        raise ValueError("Unexpected interface qualification Save response")
    return saved


def validate_storage_result(result, spec):
    """Validate identity and accounting without turning a failed run into PASS."""
    if (result.get("run_id") != RUN_ID or result.get("status") not in {PASS, "CODE_NOT_QUALIFIED"}
            or result.get("automatic_replay") is not False or result.get("a03_open") is not False):
        raise ValueError("Interface result identity differs")
    budget = result.get("counts")
    if budget is not None:
        if budget.get("run_id") != RUN_ID or budget.get("binding") != spec["binding"]:
            raise ValueError("Interface counter identity differs")
        counts = budget["counts"]
        if any(type(value) is not int or value < 0 for value in counts.values()):
            raise ValueError("Interface counters must be nonnegative integers")
        if any(counts.get(key, 0) > limit for key, limit in spec["limits"].items()
               if key in {"controls", "physics_steps", "resets", "restores", "renders",
                          "active_queries", "shadow_queries", "optimizer_updates"}):
            raise ValueError("Interface resource counter exceeds its frozen limit")
        if (counts["controls"] < spec["initial_controls"] or counts["controls"] > 512
                or counts["controls"] - spec["initial_controls"] > 512 - spec["initial_controls"]
                or counts["physics_steps"] != 50 * counts["controls"]
                or counts["optimizer_updates"] != 0):
            raise ValueError("Interface control budget differs")
    matrix = result.get("matrix")
    if matrix is not None and (matrix.get("run_id") != RUN_ID or matrix.get("binding") != spec["binding"]):
        raise ValueError("Interface matrix identity differs")
    if result["status"] == PASS:
        validate_result(result, spec)


def validate_result(result, spec):
    budget, matrix = result["counts"], result["matrix"]
    if (type(result.get("active_seconds")) not in (int, float)
            or not 0 <= result["active_seconds"] <= spec["active_seconds"]):
        raise ValueError("Interface active duration differs")
    if (result["status"] != PASS or budget["pending"] is not None
            or matrix.get("status") != PASS or matrix.get("counts") != budget["counts"]
            or matrix.get("stop_resume") is not True or matrix.get("optimizer_updates") != 0
            or matrix.get("a03_open") is not False):
        raise ValueError("Interface qualification did not pass")
    cases = matrix["cases"]
    if len(cases) != 8 or len(spec["roots"]) != 8:
        raise ValueError("Eight paired interface roots are required")
    compared = sum(case["compared_controls"] for case in cases)
    expected_counts = dict(controls=spec["initial_controls"] + 8 + 2 * compared,
                          resets=8, restores=17, renders=33 + 2 * compared,
                          active_queries=2 * compared, shadow_queries=compared, optimizer_updates=0)
    expected_counts["physics_steps"] = expected_counts["controls"] * 50
    if budget["counts"] != expected_counts:
        raise ValueError("Interface counters do not reconcile to paired cases")
    for index, (case, root) in enumerate(zip(cases, spec["roots"])):
        if (case.get("case") != index or case.get("seed") != root["reset_seed"]
                or case.get("condition") != root["condition"]
                or case.get("fte_seed") != 6101 + index % 2
                or case.get("paired_equal") is not True
                or case.get("external_stop_resume") is not (index == 0)
                or type(case.get("compared_controls")) is not int
                or not 0 < case["compared_controls"] <= spec["branch_controls"]
                or (index == 0 and case["compared_controls"] < 14)
                or case.get("trace_sha256") != case.get("baseline_trace_sha256")
                or case.get("baseline_trace_sha256") != case.get("shadow_trace_sha256")):
            raise ValueError("Interface paired branch differs")
        for key in ("trace_sha256", "baseline_trace_sha256", "shadow_trace_sha256", "cut_sha256"):
            if not re.fullmatch(r"[a-f0-9]{64}", case.get(key, "")):
                raise ValueError("Interface trace proof is missing")


def validate_archive(archive):
    if (set(archive) != {"name", "bytes", "sha256", "files"}
            or type(archive["bytes"]) is not int or not 0 < archive["bytes"] <= MAX_BYTES
            or not re.fullmatch(r"[a-f0-9]{64}", archive["sha256"])
            or archive["name"] != f"doastra_{RUN_ID}_{archive['sha256'][:16]}.tar.gz"
            or not 1 <= len(archive["files"]) <= 128):
        raise ValueError("Interface archive bounds differ")
    names, total = set(), 0
    for member in archive["files"]:
        name = member.get("name", "")
        path = PurePosixPath(name)
        if (set(member) != {"name", "bytes", "sha256"} or not name
                or not re.fullmatch(r"[A-Za-z0-9_./-]+", name)
                or path.is_absolute() or path.as_posix() != name
                or any(part in {"..", ".", ""} for part in name.split("/"))
                or "\\" in name or ":" in name or name in names
                or type(member["bytes"]) is not int or member["bytes"] < 0
                or not re.fullmatch(r"[a-f0-9]{64}", member["sha256"])):
            raise ValueError("Unsafe interface archive member")
        names.add(name)
        total += member["bytes"]
    if RESULT not in names or total > MAX_BYTES:
        raise ValueError("Interface archive manifest differs")


def observe(api):
    from kagglesdk.kernels.types.kernels_api_service import (ApiGetKernelRequest,
        ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    frozen = freeze()
    saved = runtime.read(FOLDER / "SAVE_RESPONSE.json")
    actual = sdk_read(api, "get_kernel", request(ApiGetKernelRequest))
    meta = actual.metadata
    if ((meta.id, meta.ref, meta.current_version_number) != (saved["kernelId"], REF, 1)
            or not meta.is_private or meta.enable_gpu or not meta.enable_internet
            or runtime.original.code_cells(json.loads(actual.blob.source)) != runtime.original.code_cells(runtime.read(FOLDER / "notebook.ipynb"))):
        raise ValueError("Interface qualification cloud source differs")
    status = sdk_read(api, "get_kernel_session_status", request(ApiGetKernelSessionStatusRequest)).status.name
    result = dict(ref=REF, kernel_id=meta.id, version=1, provider_status=status, run_id=RUN_ID,
                  source_sha256=hashlib.sha256(actual.blob.source.encode()).hexdigest(), automatic_replay=False)
    if status not in runtime.TERMINAL:
        return result
    req = request(ApiListKernelSessionOutputRequest)
    req.page_size = 100
    entries = {}
    log = "[]"
    with api.build_kaggle_client() as client:
        for page in range(3):
            output = client.kernels.kernels_api_client.list_kernel_session_output(req)
            log = output.log or log
            for entry in output.files or []:
                if entry.file_name in entries:
                    raise ValueError("Duplicate provider output names")
                entries[entry.file_name] = entry
            if len(entries) > 256:
                raise ValueError("Interface provider output inventory exceeds bound")
            if not output.next_page_token:
                break
            req.page_token = output.next_page_token
        else:
            raise ValueError("Interface output inventory pagination exceeds bound")
    for name in NAMES & entries.keys():
        body = runtime.original.read_compact(entries[name].url)
        if len(body) > 256 * 1024:
            raise ValueError("Interface compact output exceeds 256 KiB")
        path = FOLDER / name
        if path.exists() and path.read_bytes() != body:
            raise ValueError("Immutable interface qualification output changed")
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(body)
    result["compact_names"] = sorted(NAMES & entries.keys())
    if status == "COMPLETE":
        receipt = runtime.read(FOLDER / RECEIPT)
        archive = receipt["archive"]
        validate_storage_result(runtime.read(FOLDER / RESULT), frozen["spec"])
        validate_archive(archive)
        if (receipt["run_id"] != RUN_ID or receipt["automatic_replay"] is not False
                or receipt["status"] != "A02_INTERFACE_ARCHIVED_AWAITING_DRIVE"
                or receipt["modules"] != frozen["spec"]["modules"]
                or receipt["result_status"] != runtime.read(FOLDER / RESULT)["status"]
                or archive["name"] not in entries):
            raise ValueError("Interface qualification archive differs")
        location = FOLDER / "ARCHIVE_LOCATION.private.json"
        if location.exists():
            prior = runtime.read(location)
            if prior["identity"] != result or prior["archive"] != archive:
                raise ValueError("Original interface archive binding changed")
        else:
            immutable(location, {"identity": result, "archive": archive, "url": entries[archive["name"]].url})
        result["archive"] = {key: archive[key] for key in ("name", "bytes", "sha256")}
    else:
        logs = log.encode()
        if len(logs) > 256 * 1024:
            raise ValueError("Interface qualification failure log exceeds compact bound")
        immutable(FOLDER / "TERMINAL_LOG.json", json.loads(logs))
        result.update(log_sha256=hashlib.sha256(logs).hexdigest(), output_file_count=len(entries))
    immutable(FOLDER / "READBACK.json", result)
    return result


def binding():
    frozen = freeze()
    compute = runtime.read(FOLDER / "READBACK.json")
    receipt = runtime.read(FOLDER / RECEIPT)
    raw = (FOLDER / RESULT).read_bytes()
    if len(raw) > 256 * 1024:
        raise ValueError("Interface compact result exceeds 256 KiB")
    validate_storage_result(json.loads(raw), frozen["spec"])
    validate_archive(receipt["archive"])
    if json.loads(raw)["status"] == PASS:
        members = {row["name"]: row for row in receipt["archive"]["files"]}
        required = {"ATTEMPT.json", "WORKER_SPEC.json", "BUDGET.json", "MATRIX.json",
                    "PAUSED_NATIVE.npz", "PAUSED_CONTROLLER.json", "PAUSED.json",
                    "STOP_CONSUMED.json", "RESUME_PROCESS.json"}
        if not required.issubset(members):
            raise ValueError("Complete native and STOP recovery evidence must be archived")
        for directory, pins in (("processors", frozen["spec"]["processor_pins"]),
                                ("heads", frozen["spec"]["head_pins"])):
            for name, pin in pins.items():
                member = members.get(f"inputs/{directory}/{name}")
                if member is None or any(member[key] != pin[key] for key in ("bytes", "sha256")):
                    raise ValueError("Complete frozen model inputs must be archived")
    if (receipt["run_id"] != RUN_ID or receipt["status"] != "A02_INTERFACE_ARCHIVED_AWAITING_DRIVE"
            or receipt["automatic_replay"] is not False
            or receipt["modules"] != frozen["spec"]["modules"]
            or receipt["result_status"] != json.loads(raw)["status"]):
        raise ValueError("Interface receipt identity differs")
    compact = {"name": RESULT, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    saved = runtime.read(FOLDER / "SAVE_RESPONSE.json")
    if (compute["provider_status"] != "COMPLETE" or compute["run_id"] != RUN_ID
            or compute.get("ref") != REF or compute.get("version") != 1
            or compute.get("kernel_id") != saved["kernelId"]
            or compute.get("automatic_replay") is not False
            or not re.fullmatch(r"[a-f0-9]{64}", compute.get("source_sha256", ""))
            or compute["archive"] != {key: receipt["archive"][key] for key in ("name", "bytes", "sha256")}
            or compact not in receipt["archive"]["files"]):
        raise ValueError("Interface qualification result is not bound to its archive")
    return dict(compute=compute, spec={**frozen["spec"], "folder_id": DESTINATION},
                archive=receipt["archive"], compact_result=compact)


def accept(spec, bodies, identity):
    bound = binding()
    receipt = json.loads(bodies["AB_A_DRIVE_RECEIPT.json"])
    result = json.loads(bodies[RESULT])
    validate_storage_result(result, spec)
    if spec != bound["spec"] or bodies[RESULT] != (FOLDER / RESULT).read_bytes():
        raise ValueError("Interface compact result changed")
    archive, uploaded = receipt["archive"], receipt["uploaded"]
    if (receipt["schema"] != "cloud-direct-write-v1" or receipt["run_id"] != RUN_ID
            or receipt["folder_id"] != DESTINATION or receipt["status"] != "FULL_BYTE_SHA256_PASS"
            or receipt["automatic_replay"] is not False or receipt["scientific_calls"] != 0
            or receipt["compute"] != bound["compute"] or archive != bound["archive"]
            or receipt["compact_results"] != [bound["compact_result"]]
            or uploaded["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or uploaded["file_id"] != receipt["intended_file_id"]
            or any(uploaded[key] != archive[key] for key in ("name", "bytes", "sha256"))):
        raise ValueError("Interface qualification Drive receipt failed")
    drive = publisher.drive_session()
    with drive.request("GET", f"https://www.googleapis.com/drive/v3/files/{uploaded['file_id']}",
                       params={"fields": "id,name,size,sha256Checksum,parents,trashed"}) as response:
        current = response.json()
    if (current["id"] != uploaded["file_id"] or current["name"] != archive["name"]
            or int(current["size"]) != archive["bytes"] or current["sha256Checksum"] != archive["sha256"]
            or current["parents"] != [DESTINATION] or current["trashed"]):
        raise ValueError("Independent interface qualification Drive metadata differs")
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
        raise SystemExit(f"Interface qualification operation stopped: {type(error).__name__}; reconcile the saved run identity") from None
