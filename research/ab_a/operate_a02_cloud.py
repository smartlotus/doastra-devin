"""Prepare, stage once, and observe the private AB-A native probe."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from a02_cloud_native import digest, write_json

TASK = Path(__file__).resolve().parents[2]
PROJECT = Path(subprocess.check_output(
    ["git", "-C", str(TASK), "rev-parse", "--path-format=absolute", "--git-common-dir"], text=True
).strip()).parent
sys.path.insert(0, str(PROJECT))
REPORT = TASK / "reports/ab_a/A02"
RUNS = PROJECT / ".runtime/ab_a_cloud"
FIRST_RUN = "ab_a_a02_native_20261110_001"
REPAIR_RUN = "ab_a_a02_native_20261110_002"
REF = "lotus30/doastra-ab-a-a02-native-cloud-20261110"
TITLE = "doastra-ab-a-a02-native-cloud-20261110"
LEASE = 2400
TRANSPORT_SHA = "df966e19dc16fa498b0feb827a7553fa47c110d549436bc24af79fea94c83292"
NAMES = {"AB_A_ARCHIVE_INTENT.json", "AB_A_DRIVE_RECEIPT.json",
         "AB_A_NATIVE_RESULT.json", "AB_A_NATIVE_FAILURE.json"}


def read(path):
    return json.loads(path.read_bytes())


def proof(path):
    return {"bytes": path.stat().st_size, "sha256": digest(path)}


def prepare(run_id):
    old = read(REPORT / "KAGGLE_NATIVE_CONTINUATION_CONTRACT.json")
    gpu = read(REPORT / "KAGGLE_GPU_CONTRACT.json")
    original = read(REPORT / "DRIVE_ARCHIVE_NATIVE_002.json")
    bound = old["cloud_inputs"]
    native = bound["native_drive_archive"]
    if any(native[key] != original["uploaded"][key] for key in ("file_id", "bytes", "sha256")):
        raise ValueError("AB-A native archive differs from the accepted input")
    members = original["manifest"]["files"]
    paths = {}
    for label, name in (("scene", "human_env.xml"), ("info", "info.json"), ("env", "env_gym_ee.py")):
        row, = [item for item in members if Path(item["archive_name"]).name == name]
        paths[label] = {"name": name, "sha256": row["sha256"]}
    spec = dict(run_id=run_id, folder_id=native["folder_id"], native=native, native_paths=paths,
                reset_seed=old["bounded_scope"]["reset_seed"], action=old["bounded_scope"]["action"],
                noise_seed=9217, diffusion_seed=9218, work_seconds=2100,
                teacher_manifest_sha256=gpu["dataset_sources"][1]["input_manifest_sha256"],
                teacher_sha256=bound["teacher_dataset"]["teacher_model_sha256"],
                environment_manifest_sha256=bound["environment_dataset"]["manifest_sha256"])
    sources = [bound["teacher_dataset"]["slug"] + "/2", bound["environment_dataset"]["slug"] + "/1"]
    transport = PROJECT / "research/act_cloud_first/drive_export.py"
    worker = Path(__file__).with_name("a02_cloud_native.py")
    if digest(transport) != TRANSPORT_SHA:
        raise ValueError("The ACT055-verified Drive transport changed")
    for path in (PROJECT / "STOP", REPORT / "STOP", RUNS / run_id / "STOP"):
        if path.exists():
            raise RuntimeError("STOP applies to this A02 attempt")
    code = (
        "import sys, tempfile\nfrom pathlib import Path\n"
        "with tempfile.TemporaryDirectory(prefix='ab-a-src-') as tmp:\n"
        f"    (Path(tmp)/'act_drive_transport.py').write_text({transport.read_text('utf8')!r}, encoding='utf8')\n"
        f"    (Path(tmp)/'a02_cloud_native.py').write_text({worker.read_text('utf8')!r}, encoding='utf8')\n"
        "    sys.path.insert(0, tmp)\n    import a02_cloud_native\n"
        f"    a02_cloud_native.main({spec!r})\n"
    )
    compile(code, REF, "exec")
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                    cells=[dict(cell_type="code", id="ab-a-a02-native", execution_count=None,
                                metadata={}, outputs=[], source=code.splitlines(True))])
    return spec, sources, notebook


def check_account(api, sources):
    from research.b1_remaining_kaggle_20261025.dataset_transport import indexed_files, metadata
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.kaggle_adapter_20261024.account import normalized_quota

    for source in sources:
        slug, version = source.rsplit("/", 1)
        if metadata(api, slug) != {"private": True, "version": int(version)}:
            raise ValueError("A02 input dataset version or privacy differs")
    files = indexed_files(api, sources[0])
    if files.get("model.safetensors") != 1066229968 or files.get("AB_A_INPUT_MANIFEST.json") != 1918:
        raise ValueError("Kaggle teacher input index differs")
    q = normalized_quota(sdk_read(api, "get_accelerator_quota_statistics"))["gpuQuota"]
    total, used, reserved = (float(q[key].removesuffix("s"))
                             for key in ("totalTimeAllowed", "timeUsed", "timeReserved"))
    if total - used - reserved < LEASE:
        raise RuntimeError("Kaggle GPU quota below frozen lease")
    return {"gpu_remaining_seconds": total - used - reserved, "gpu_reserved_seconds": reserved}


def request_for(kind, version):
    query = kind()
    query.user_name, query.kernel_slug = REF.split("/")
    if version is not None:
        query.version_label = f"v{version}"
    return query


def stage(api, run_id):
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiSaveKernelRequest, KernelExecutionType
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport

    spec, sources, notebook = prepare(run_id)
    run = RUNS / run_id
    if run.exists():
        raise FileExistsError("A02 attempt exists; observe the exact attempt, never resend")
    quota = check_account(api, sources)
    expected_version = 1
    request = ApiSaveKernelRequest()
    if run_id == REPAIR_RUN:
        prior = [observe(api, FIRST_RUN, version) for version in (2, 3)]
        if any(row.get("status") != "A02_PRE_WORKER_TEMP_ROOT_MISSING" for row in prior):
            raise ValueError("Both original versions must reconcile as pre-worker failures")
        old = read(RUNS / FIRST_RUN / "SAVE_ATTEMPT.json")
        if {**spec, "run_id": FIRST_RUN} != old["spec"] or sources != old["dataset_sources"]:
            raise ValueError("The runtime repair changed the frozen inputs or scientific scope")
        current = sdk_read(api, "get_kernel", request_for(ApiGetKernelRequest, None)).metadata
        if (current.id, current.current_version_number, current.title) != (prior[1]["kernel_id"], 3, TITLE):
            raise ValueError("A02 provider head changed during recovery")
        request.id = current.id
        expected_version = 4
        previous = {"prior_pre_worker_failures": prior}
    else:
        previous = {"targeted_absence": targeted_absence(
            api, REF, {"ref": "lotus30/doastra-ab-a-a02-gpu-teacher-query-20261108"}
        )}
    run.mkdir(parents=True)
    write_json(run / "notebook.ipynb", notebook)
    write_json(run / "SAVE_ATTEMPT.json", {
        "ref": REF, "run_id": run_id, "scope": "A02 engineering only: 1 native control, 1 teacher query, 0 updates",
        "spec": spec, "dataset_sources": sources, "lease_seconds": LEASE, "quota": quota,
        "notebook": proof(run / "notebook.ipynb"), "expected_draft_version": expected_version, **previous,
        "transport_sha256": TRANSPORT_SHA, "automatic_replay": False, "background": False,
        "authorization": "USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
    })
    request.slug, request.new_title = REF, TITLE
    request.text = (run / "notebook.ipynb").read_text("utf8")
    request.language, request.kernel_type = "python", "notebook"
    request.is_private, request.enable_gpu, request.enable_internet = True, True, True
    request.enable_tpu = False
    request.machine_shape = "NvidiaTeslaT4"
    request.dataset_data_sources = sources
    request.session_timeout_seconds = LEASE
    request.kernel_execution_type = KernelExecutionType.QUICK_SAVE
    with api.build_kaggle_client() as client, single_save_transport(client):
        saved = client.kernels.kernels_api_client.save_kernel(request).to_dict()
    write_json(run / "SAVE_RESPONSE.json", saved)
    if (saved["versionNumber"] != expected_version
            or saved["ref"].removeprefix("/code/").lstrip("/") != REF
            or (expected_version > 1 and saved["kernelId"] != request.id)):
        raise ValueError("A02 Save identity differs. Reconcile the existing Save.")
    return saved


def code_cells(notebook):
    return ["".join(cell["source"]) for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "".join(cell["source"]).strip()]


def read_compact(url):
    import requests
    with requests.get(url, stream=True, timeout=(15, 45)) as response:
        response.raise_for_status()
        body = bytearray()
        for part in response.iter_content(8192):
            body.extend(part)
            if len(body) > 256 * 1024:
                raise ValueError("AB-A output exceeds compact transfer limit")
    return bytes(body)


def accept(spec, bodies, identity):
    import os
    run_id = spec["run_id"]
    receipt = json.loads(bodies["AB_A_DRIVE_RECEIPT.json"])
    result_body = bodies["AB_A_NATIVE_RESULT.json"]
    result = json.loads(result_body)
    a, u = receipt["archive"], receipt["uploaded"]
    key = ("name", "bytes", "sha256")
    result_proof = {"name": "AB_A_NATIVE_RESULT.json", "bytes": len(result_body),
                    "sha256": hashlib.sha256(result_body).hexdigest()}
    if (receipt["run_id"] != run_id or receipt["folder_id"] != spec["folder_id"]
            or receipt["automatic_replay"] is not False or receipt["status"] != "FULL_BYTE_SHA256_PASS"
            or u["provider_readback"] != "FULL_BYTE_SHA256_PASS"
            or u["file_id"] != receipt["intended_file_id"]
            or tuple(a[k] for k in key) != tuple(u[k] for k in key)
            or a["name"] != f"doastra_{run_id}_{a['sha256'][:16]}.tar.gz"
            or receipt["compact_results"] != [result_proof]
            or {item["name"] for item in a["files"]} != {"AB_A_NATIVE_RESULT.json", "native_trace.npz"}
            or result_proof not in a["files"]):
        raise ValueError("The exact cloud archive receipt did not verify")
    if (result["run_id"] != run_id or result["status"] != "A02_NON_RESET_TEACHER_QUERY_PASS_ENGINEERING_ONLY"
            or result["control_window"] != [0, 1] or result["reset_seed"] != spec["reset_seed"]
            or result["action"] != spec["action"] or result["teacher_sha256"] != spec["teacher_sha256"]
            or result["native_archive_sha256"] != spec["native"]["sha256"]
            or result["scene_sha256"] != spec["native_paths"]["scene"]["sha256"]
            or [result[k] for k in ("resets", "native_controls", "model_queries", "model_constructions", "optimizer_steps")]
            != [1, 1, 1, 1, 0]):
        raise ValueError("The result exceeded or differs from the frozen scope")
    proxy = os.environ.get("AB_A_DRIVE_PROXY", "http://127.0.0.1:1091")
    env = dict(os.environ, HTTPS_PROXY=proxy, HTTP_PROXY=proxy)
    current = json.loads(subprocess.check_output(
        [str(Path.home() / ".local/bin/rclone.exe"), "lsjson", "--stat", "--hash",
         "gdrive:doastra-ab-a-20261108/" + a["name"], "--retries", "1", "--low-level-retries", "1",
         "--contimeout", "8s", "--timeout", "15s"], env=env, timeout=30))
    if (current["ID"], current["Name"], current["Size"], current["Hashes"]["sha256"]) != (
        u["file_id"], a["name"], a["bytes"], a["sha256"]
    ):
        raise ValueError("Current Drive object identity does not match")
    return {**identity, "status": result["status"], "archive": u, "result": result,
            "provider_mutations": 0, "automatic_replay": False,
            "observed_utc": datetime.now(timezone.utc).isoformat(), "a03_open": False}


def observe(api, run_id, version):
    from kagglesdk.kernels.types.kernels_api_service import (ApiGetKernelRequest,
        ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest)
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read

    run = RUNS / run_id
    attempt = read(run / "SAVE_ATTEMPT.json")
    saved = read(run / "SAVE_RESPONSE.json")
    draft = attempt.get("expected_draft_version", 1)
    if proof(run / "notebook.ipynb") != attempt["notebook"] or saved["versionNumber"] != draft:
        raise ValueError("A02 draft proof differs")
    current = sdk_read(api, "get_kernel", request_for(ApiGetKernelRequest, None)).metadata
    version = version or current.current_version_number
    allowed = (1, 2, 3) if run_id == FIRST_RUN else (draft, draft + 1)
    if current.current_version_number < version or version not in allowed:
        raise ValueError("A02 notebook has an unexpected version; reconcile without resend")
    actual = sdk_read(api, "get_kernel", request_for(ApiGetKernelRequest, version))
    meta = actual.metadata
    if ((meta.id, meta.ref, meta.current_version_number) != (saved["kernelId"], REF, version)
            or not meta.is_private or not meta.enable_gpu or not meta.enable_internet
            or meta.machine_shape != "NvidiaTeslaT4"
            or set(meta.dataset_data_sources) != {source.rsplit("/", 1)[0] for source in attempt["dataset_sources"]}
            or code_cells(json.loads(actual.blob.source)) != code_cells(read(run / "notebook.ipynb"))):
        raise ValueError("A02 Kaggle provider source/settings differ from the frozen draft")
    status = sdk_read(api, "get_kernel_session_status", request_for(ApiGetKernelSessionStatusRequest, version)).status.name
    identity = dict(ref=REF, kernel_id=meta.id, version=version, provider_status=status, run_id=run_id,
                    source_sha256=hashlib.sha256(actual.blob.source.encode()).hexdigest())
    if status not in {"COMPLETE", "ERROR", "CANCELLED", "CANCELED"}:
        return identity
    request = request_for(ApiListKernelSessionOutputRequest, version)
    request.page_size = 100
    with api.build_kaggle_client() as client:
        output = client.kernels.kernels_api_client.list_kernel_session_output(request)
    if output.next_page_token:
        raise ValueError("Unexpected large A02 terminal inventory")
    if version == draft:
        render_only = ("[NbConvertApp]", "/usr/local/lib/python3.13/dist-packages/mistune.py:",
                       "/usr/local/lib/python3.13/dist-packages/nbconvert/",
                       "cells[i][c] = re.sub(", "text = re.sub(")
        logs = json.loads(output.log or "[]")
        if output.files or any(not row["data"].strip().startswith(render_only) for row in logs):
            raise ValueError("The quick-save version has execution evidence; reconcile without replay")
        return {**identity, "status": "EDITOR_DRAFT_READY_NO_EXECUTION", "file_count": 0}
    bodies = {item.file_name: read_compact(item.url) for item in output.files or [] if item.file_name in NAMES}
    dest = run / f"v{version}"
    dest.mkdir(exist_ok=True)
    for name, body in bodies.items():
        path = dest / name
        if path.exists():
            if path.read_bytes() != body:
                raise ValueError("Immutable provider receipt changed")
        else:
            with path.open("xb") as f:
                f.write(body)
    if status == "ERROR" and not output.files and run_id == FIRST_RUN:
        logs = json.loads(output.log or "[]")
        pattern = r"^FileNotFoundError: \[Errno 2\] No such file or directory: '/kaggle/temp/ab-a-src-[a-z0-9_]+'$"
        if any(re.fullmatch(pattern, line.strip()) for row in logs for line in row["data"].splitlines()):
            return {**identity, "status": "A02_PRE_WORKER_TEMP_ROOT_MISSING", "failure_path": "/kaggle/temp",
                    "file_count": 0, "scientific_calls": 0, "drive_writes": 0, "automatic_replay": False}
    if status == "COMPLETE" and {"AB_A_DRIVE_RECEIPT.json", "AB_A_NATIVE_RESULT.json"} <= bodies.keys():
        value = accept(attempt["spec"], bodies, identity)
        if not (dest / "ACCEPTANCE.json").exists():
            write_json(dest / "ACCEPTANCE.json", value)
        return value
    return {**identity, "status": "A02_NOT_ACCEPTED_RECONCILE_SAME_RUN",
            "compact_outputs": sorted(bodies), "automatic_replay": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("check", "stage", "observe"))
    parser.add_argument("--version", type=int)
    parser.add_argument("--attempt", type=int, choices=(1, 2))
    args = parser.parse_args()
    run_id = REPAIR_RUN if args.attempt == 2 or (args.attempt is None and (RUNS / REPAIR_RUN / "SAVE_RESPONSE.json").exists()) else FIRST_RUN
    if args.operation == "check":
        spec, sources, notebook = prepare(run_id)
        result = dict(spec=spec, sources=sources, cell_bytes=len(code_cells(notebook)[0].encode()))
    else:
        from research.kaggle_adapter_20261024.account import authenticated_api
        api = authenticated_api()
        result = stage(api, run_id) if args.operation == "stage" else observe(api, run_id, args.version)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
