"""Run the A02 native environment preflight and compute once on Kaggle."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

import operate_a02_cloud as original
from a02_cloud_native import digest, write_json


PROJECT = original.PROJECT
TASK = Path(__file__).resolve().parents[2]
ROOT = PROJECT / ".runtime/ab_a_cloud"
MODULES = ("a02_cloud_native.py", "a02_cloud_runtime.py")
SOURCES = [
    "lotus30/doastra-ab-a-g05-teacher-input-20261107-001/2",
    "lotus30/doastra-original-cp313-environment-20261024-v2/1",
    "lotus30/doastra-mx-native-environment-20261025-v1/1",
    "lotus30/doastra-smol-native-qual-input-20261101-028/1",
]
CASES = {
    "preflight": ("ab_a_a02_envcheck_20261110_001", "doastra-ab-a-a02-envcheck-20261110-001"),
    "compute": ("ab_a_a02_native_20261110_003", "doastra-ab-a-a02-native-compute-20261110-003"),
    "bootstrap_preflight": ("ab_a_a02_envcheck_20261110_002", "doastra-ab-a-a02-envcheck-20261110-002"),
    "compute_repair": ("ab_a_a02_native_20261110_004", "doastra-ab-a-a02-native-compute-20261110-004"),
    "compute_restart": ("ab_a_a02_native_20261110_005", "doastra-ab-a-a02-native-compute-20261110-005"),
    "adjacent_preflight": ("ab_a_a02_envcheck_20261110_003", "doastra-ab-a-a02-envcheck-20261110-003"),
    "compute_adjacent": ("ab_a_a02_native_20261110_006", "doastra-ab-a-a02-native-compute-20261110-006"),
}
CURRENT_COMPUTE = "compute_adjacent"
CANCELLED = {"CANCEL_ACKNOWLEDGED", "CANCELLED", "CANCELED"}
TERMINAL = {"COMPLETE", "ERROR"} | CANCELLED
COMPACT_NAMES = {
    "AB_A_ENV_PREFLIGHT.json", "AB_A_COMPUTE_RECEIPT.json", "AB_A_NATIVE_RESULT.json",
    "AB_A_NATIVE_FAILURE.json", "AB_A_WORK_PROGRESS.json", "AB_A_COMPUTE_STATUS.json",
    "AB_A_NATIVE_TRANSITION.json", "AB_A_ADJACENT_PREFLIGHT.json",
}


def read(path):
    return json.loads(path.read_bytes())


def bound_spec(mode):
    source = ROOT / "ab_a_a02_native_20261110_002/SAVE_ATTEMPT.json"
    prior = read(source)
    run_id, slug = CASES[mode]
    lock_path = PROJECT / "research/pusht_formal_eval_20261024/restore_environment.py"
    lock_source = lock_path.read_text("utf8")
    tree = ast.parse(lock_source)
    function, = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "native_lock_without_fsspec"]
    packet_manifest = TASK / "reports/ab_a/A02/NATIVE_CLOUD_INPUT_MANIFEST.json"
    packet = read(packet_manifest)
    spec = dict(prior["spec"], mode="compute" if mode.startswith("compute") else "preflight", run_id=run_id,
                native_environment={"bytes": 34088960,
                    "sha256": "6cf319965ab52bbeb48c49dd918c0f3e9496070478405921738956ec85057378",
                    "manifest_sha256": "198c2e4592432598ceb3180917f39a653bd496988eebdf3abc1d1171103e3bc6"},
                native_packet={**packet["packet"], "manifest_sha256": digest(packet_manifest)},
                native_lock_function=ast.get_source_segment(lock_source, function),
                native_lock_source_sha256=digest(lock_path),
                mujoco_library_sha256="23841520ecf60ad648405674a757f260949f7cf6b44deb284398b9851b3f061d")
    if mode == "adjacent_preflight":
        spec["verify_adjacent_inputs"] = True
    if mode == "compute_adjacent":
        report = TASK / "reports/ab_a/A02/ADJACENT_PROBE_006_SCOPE.json"
        scope = read(report)
        split = PROJECT / scope["training_split"]["path"]
        if (original.proof(split) != scope["training_split"]["proof"]
                or scope["training_root"] not in read(split)["train"]
                or scope["training_root"] in read(split)["validation"]):
            raise ValueError("The separate training-root fixture identity changed")
        spec["reset_seed"] = scope["training_root"]["reset_seed"]
    modules = {name: (Path(__file__).parent / name).read_text("utf8") for name in MODULES}
    transport = PROJECT / "research/act_cloud_first/drive_export.py"
    if digest(transport) != original.TRANSPORT_SHA:
        raise ValueError("The verified archive transport source changed")
    modules["act_drive_transport.py"] = transport.read_text("utf8")
    cell = ("import sys,tempfile\nfrom pathlib import Path\n"
            "with tempfile.TemporaryDirectory(prefix='ab-a-runtime-src-') as tmp:\n"
            f"    modules={modules!r}\n"
            "    for name,body in modules.items():\n"
            "        (Path(tmp)/name).write_text(body,encoding='utf8')\n"
            "    sys.path.insert(0,tmp)\n"
            "    from a02_cloud_runtime import main\n"
            f"    main({spec!r})\n")
    compile(cell, slug, "exec")
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}},
                    cells=[dict(cell_type="code", id=slug, source=cell.splitlines(True),
                                execution_count=None, metadata={}, outputs=[])])
    return spec, notebook, modules


def query(kind, slug):
    req = kind()
    req.user_name, req.kernel_slug, req.version_label = "lotus30", slug, "v1"
    return req


def verify_preflight(mode="compute"):
    child_bootstrap = mode in {"compute_repair", "compute_restart", "compute_adjacent"}
    case = "bootstrap_preflight" if child_bootstrap else "preflight"
    if mode == "compute_adjacent":
        case = "adjacent_preflight"
    path = ROOT / CASES[case][0] / "READBACK.json"
    passed = read(path)
    receipt = read(path.parent / "AB_A_ENV_PREFLIGHT.json")
    if passed["provider_status"] != "COMPLETE" or receipt["status"] != "A02_NATIVE_IMPORT_PASS":
        raise ValueError("The exact native import preflight is required")
    if [receipt[key] for key in ("model_constructions", "model_queries", "native_controls")] != [0, 0, 0]:
        raise ValueError("Unexpected preflight calls")
    if child_bootstrap:
        intent = read(path.parent / "SAVE_ATTEMPT.json")
        # The notebook serializes read_text() as UTF-8; compare those exact
        # frozen cloud bytes, rather than a Windows checkout's CRLF bytes.
        if (receipt.get("child_worker_entry") != "EXPLICIT_MODULE_DIRECTORY_IMPORT_PASS"
                or receipt.get("worker_module_sha256") != intent["modules"]["a02_cloud_native.py"]):
            raise ValueError("The exact child worker bootstrap must pass before compute")
        if any(intent["modules"][name] != hashlib.sha256(
                Path(__file__).with_name(name).read_text("utf8").encode()).hexdigest() for name in MODULES):
            raise ValueError("The cloud-verified worker or child bootstrap changed")
    if mode == "compute_adjacent":
        adjacent = read(path.parent / "AB_A_ADJACENT_PREFLIGHT.json")
        if (adjacent.get("status") != "A02_ADJACENT_INFERENCE_BATCH_PASS"
                or any(adjacent.get(key) != 0 for key in ("model_constructions", "model_queries", "native_controls"))
                or adjacent.get("tensor_shapes") != {"observation.state": [1, 2, 5],
                                                     "observation.images": [1, 2, 2, 3, 224, 224]}):
            raise ValueError("The exact observation-only processor regression is required")
    return original.proof(path)


def verify_cancelled_predecessor(api, spec, modules):
    old = ROOT / CASES["compute_repair"][0]
    identity = observe(api, "compute_repair")
    if (identity["kernel_id"] != 144200013 or identity["provider_status"] not in CANCELLED
            or identity.get("output_file_count") != 0 or identity.get("log_entry_count") != 0
            or (old / "ci_publisher/TRANSFER_ATTEMPT.json").exists()
            or (old / "publisher/SAVE_ATTEMPT.json").exists()):
        raise ValueError("The previous A02 run must be cancelled with no execution or publication evidence")
    prior = read(old / "SAVE_ATTEMPT.json")
    if (spec != {**prior["spec"], "run_id": spec["run_id"]} or prior["dataset_sources"] != SOURCES
            or prior["modules"] != {name: hashlib.sha256(body.encode()).hexdigest() for name, body in modules.items()}):
        raise ValueError("The restart changed the cancelled run's frozen scientific scope or worker")
    return identity


def launch(api, mode):
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    spec, notebook, modules = bound_spec(mode)
    compute = mode.startswith("compute")
    if mode == "compute_repair":
        old_folder = ROOT / CASES["compute"][0]
        closed = read(old_folder / "PRE_WORKER_RECONCILIATION.json")
        if (closed.get("closed") is not True or closed.get("archive_created") is not False
                or closed.get("failure") != "ModuleNotFoundError: No module named 'a02_cloud_native'"
                or closed.get("readback_proof") != original.proof(old_folder / "READBACK.json")
                or [closed.get(key) for key in ("model_constructions", "model_queries", "native_controls", "resets")]
                != [0, 0, 0, 0]):
            raise ValueError("The original bootstrap failure must reconcile with zero scientific calls")
    run_id, slug = CASES[mode]
    folder = ROOT / run_id
    if folder.exists():
        raise FileExistsError("Reconcile the existing A02 cloud attempt")
    preflight = verify_preflight(mode) if compute else None
    for stop in (PROJECT / "STOP", TASK / "reports/ab_a/A02/STOP", folder / "STOP"):
        if stop.exists():
            raise RuntimeError("STOP applies to this A02 workload")
    quota = original.check_account(api, SOURCES) if compute else None
    for source in SOURCES:
        slug_ref, version = source.rsplit("/", 1)
        if metadata(api, slug_ref) != {"private": True, "version": int(version)}:
            raise ValueError("Cloud input dataset changed")
    absence = targeted_absence(api, "lotus30/" + slug,
                              {"ref": "lotus30/doastra-ab-a-a02-native-cloud-20261110"})
    predecessor = verify_cancelled_predecessor(api, spec, modules) if mode == "compute_restart" else None
    if mode == "compute_adjacent":
        old = ROOT / CASES["compute_restart"][0]
        closed = read(TASK / "reports/ab_a/A02/NATIVE_COMPUTE_005_TERMINAL_LOG.json")
        prior_spec = read(old / "SAVE_ATTEMPT.json")["spec"]
        if (closed["compute"] != read(old / "READBACK.json") or closed["control_completed"] != 1
                or closed["model_queries"] != 0 or closed["recoverable_observation_archive"] is not False
                or spec["reset_seed"] == prior_spec["reset_seed"]
                or spec != {**prior_spec, "run_id": run_id, "reset_seed": spec["reset_seed"]}):
            raise ValueError("Reconcile the completed predecessor control and preserve the new probe's fixed scope")
        destination = read(TASK / "reports/ab_a/A02/ADJACENT_PROBE_006_DESTINATION.json")
        if (destination["status"] != "EXISTING_DRIVE_FOLDER_WRITABLE_NO_SAME_RUN_OBJECT"
                or (destination["run_id"], destination["folder_id"]) != (run_id, spec["folder_id"])):
            raise ValueError("The existing A-line Drive destination must be verified")
    folder.mkdir()
    write_json(folder / "notebook.ipynb", notebook)
    intent = dict(ref="lotus30/" + slug, spec=spec, dataset_sources=SOURCES,
                  notebook=original.proof(folder / "notebook.ipynb"),
                  modules={key: hashlib.sha256(body.encode()).hexdigest() for key, body in modules.items()},
                  preflight=preflight, quota=quota, absence=absence, automatic_replay=False,
                  authorization="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
                  scientific_calls_cap={"model_queries": int(compute),
                                        "native_controls": int(compute), "optimizer_steps": 0})
    if predecessor is not None:
        intent.update(cancelled_predecessor=predecessor, restart_authorization="USER_REQUEST_AFTER_CANCEL_20261110")
    if mode == "compute_adjacent":
        intent.update(prior_run_reconciliation=closed, engineering_scope="separate_training_root_observation_batch",
                      drive_admission=destination)
    write_json(folder / "SAVE_ATTEMPT.json", intent)
    req = ApiSaveKernelRequest()
    req.slug, req.new_title = intent["ref"], slug
    req.text = (folder / "notebook.ipynb").read_text("utf8")
    req.language, req.kernel_type, req.is_private = "python", "notebook", True
    req.enable_gpu, req.enable_tpu, req.enable_internet = compute, False, False
    if compute:
        req.machine_shape = "NvidiaTeslaT4"
    req.dataset_data_sources = SOURCES
    req.session_timeout_seconds = original.LEASE
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(req).to_dict()
    write_json(folder / "SAVE_RESPONSE.json", saved)
    if saved["versionNumber"] != 1 or saved["ref"].removeprefix("/code/").lstrip("/") != intent["ref"]:
        raise ValueError("Unexpected Save response. Reconcile the exact saved provider.")
    return saved


def observe(api, mode):
    from kagglesdk.kernels.types.kernels_api_service import (ApiGetKernelRequest,
        ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    run_id, slug = CASES[mode]
    folder = ROOT / run_id
    saved, intent = read(folder / "SAVE_RESPONSE.json"), read(folder / "SAVE_ATTEMPT.json")
    actual = sdk_read(api, "get_kernel", query(ApiGetKernelRequest, slug))
    meta = actual.metadata
    if ((meta.id, meta.ref, meta.current_version_number) != (saved["kernelId"], intent["ref"], 1)
            or not meta.is_private or meta.enable_gpu != mode.startswith("compute")
            or original.code_cells(json.loads(actual.blob.source)) != original.code_cells(read(folder / "notebook.ipynb"))):
        raise ValueError("The Kaggle source identity differs")
    status = sdk_read(api, "get_kernel_session_status", query(ApiGetKernelSessionStatusRequest, slug)).status.name
    result = dict(ref=meta.ref, kernel_id=meta.id, version=1, provider_status=status, run_id=run_id,
                  source_sha256=hashlib.sha256(actual.blob.source.encode()).hexdigest(), automatic_replay=False)
    if status not in TERMINAL:
        return result
    req = query(ApiListKernelSessionOutputRequest, slug)
    req.page_size = 100
    with api.build_kaggle_client() as client:
        output = client.kernels.kernels_api_client.list_kernel_session_output(req)
    if output.next_page_token:
        raise ValueError("Unexpected large terminal inventory")
    entries = {entry.file_name: entry for entry in output.files or []}
    if status in CANCELLED:
        logs = output.log or "[]"
        log_entries = json.loads(logs)
        if not isinstance(log_entries, list):
            raise ValueError("Unexpected cancelled-run log format")
        result.update(output_file_count=len(entries), log_entry_count=len(log_entries),
                      log_sha256=hashlib.sha256(logs.encode()).hexdigest())
    for name in COMPACT_NAMES & entries.keys():
        body = original.read_compact(entries[name].url)
        path = folder / name
        if path.exists():
            if path.read_bytes() != body:
                raise ValueError("Immutable compact provider output changed")
        else:
            with path.open("xb") as stream:
                stream.write(body)
    result["compact_names"] = sorted(COMPACT_NAMES & entries.keys())
    if mode.startswith("compute") and status == "COMPLETE":
        receipt = read(folder / "AB_A_COMPUTE_RECEIPT.json")
        archive = receipt["archive"]
        if receipt["run_id"] != run_id or archive["name"] not in entries:
            raise ValueError("The cloud archive does not match the exact computation")
        location = folder / "ARCHIVE_LOCATION.private.json"
        if location.exists():
            prior = read(location)
            if prior["archive"] != archive or prior["identity"] != result:
                raise ValueError("The cloud archive identity changed")
        else:
            write_json(location, {"identity": result, "archive": archive, "url": entries[archive["name"]].url})
        result["archive"] = {key: archive[key] for key in ("name", "bytes", "sha256")}
    target = folder / "READBACK.json"
    if not target.exists():
        write_json(target, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("launch", "observe", "check"))
    parser.add_argument("mode", choices=CASES)
    args = parser.parse_args()
    if args.operation == "check":
        spec, notebook, _ = bound_spec(args.mode)
        print(json.dumps({"run_id": spec["run_id"], "cell_bytes": len(original.code_cells(notebook)[0])}))
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        api = authenticated_api()
        value = launch(api, args.mode) if args.operation == "launch" else observe(api, args.mode)
        print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
