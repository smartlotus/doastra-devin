"""Freeze and run the original SO100 B01 native qualification on Kaggle."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from cloud_preflight import ENV_COMMIT, MODULES, SOURCES, proof, read, write


REF = "lotus30/doastra-ab-b-so100-native-20261110-001"
RUN_ID = "ab-b-b01-so100-20261110-001"
OUT = "AB_B_B01_RESULT.json"
ARCHIVE = "AB_B_B01_NATIVE.tar"
MAX_BYTES = 128 * 1024**2
WORKER_FILES = ("qualification.py", "native_state.py", "native_policy.py", "serving.py")


def atomic_json(path, value):
    tmp = path.with_suffix(".part")
    with tmp.open("x", encoding="utf8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def supervise(command, env, root, run_id, deadline):
    """One controlled STOP across two exact processes on the same host."""
    import time

    def start(phase):
        return subprocess.Popen([*command, phase], env=env)

    p = start("start")
    try:
        ready = root / "PAUSE_READY.json"
        while not ready.is_file():
            code = p.poll()
            if code is not None:
                raise RuntimeError(f"first worker exited before its safe boundary ({code})")
            if time.monotonic() > deadline:
                raise TimeoutError("controlled STOP boundary deadline")
            time.sleep(.25)
        boundary = read(ready)
        if boundary != {"run_id": run_id, "case": 1, "step": 9}:
            raise ValueError("unexpected safe boundary identity")
        stop = root / "STOP.json"
        request = {**boundary, "controller_pid": os.getpid(),
                   "cause": "prospective scoped external STOP rehearsal"}
        if stop.exists():
            raise FileExistsError("a STOP already exists")
        atomic_json(stop, request)
        if p.wait(timeout=min(45, max(1, deadline - time.monotonic()))) != 75:
            raise RuntimeError("worker did not exit with a committed pause")
        paused = read(root / "PAUSED.json")
        if (paused["request"] != request or paused["worker_pid"] != p.pid
                or proof(root / "PAUSED_NATIVE.npz")["sha256"] != paused["checkpoint_sha256"]):
            raise ValueError("STOP receipt or complete native snapshot differs")
        stop.rename(root / "STOP_CONSUMED.json")
        restart = p.pid
        p = start("resume")
        atomic_json(root / "RESUME_PROCESS.json", dict(previous_pid=restart, resumed_pid=p.pid,
                                                      run_id=run_id, checkpoint_sha256=paused["checkpoint_sha256"]))
        if p.wait(timeout=max(1, deadline - time.monotonic())) != 0:
            raise RuntimeError("resumed native qualification failed")
    finally:
        if p.poll() is None:
            # Deadline/technical termination of our one owned child; pending
            # reserved operations remain unknown and will never be replayed.
            p.terminate()
            p.wait(timeout=10)


def cloud_body(spec):
    import signal
    import tarfile
    import tempfile
    import time
    from a02_cloud_native import digest, exact_file
    from a02_cloud_runtime import setup

    working = Path("/kaggle/working")
    root = working / "B01_NATIVE_EVIDENCE"
    root.mkdir(exist_ok=False)
    phase = "setup"
    matrix = failure = None
    started = time.monotonic()
    spec["deadline_monotonic"] = started + spec["active_seconds"]

    def deadline(*_):
        raise TimeoutError("B01 bounded active time")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(spec["active_seconds"])
    try:
        if datetime.now(timezone.utc) >= datetime.fromisoformat(spec["latest_compute_start_utc"]):
            raise TimeoutError("B01 latest admitted compute start expired in queue")
        with tempfile.TemporaryDirectory(prefix="ab-b-native-", dir=working) as tmp:
            scratch = Path(tmp)
            python, env, scene, teacher_manifest, _ = setup(spec, scratch)
            heads = exact_file(Path("/kaggle/input"), "AB_A_FTE_MANIFEST.json", spec["heads_manifest_sha256"])
            for relative, pin in spec["so100_files"].items():
                member = scene / relative
                if member.stat().st_size != pin["bytes"] or digest(member) != pin["sha256"]:
                    raise ValueError("original SO100 model or wrapper differs")
            phase = "native_qualification"
            atomic_json(root / "RUN_SPEC.json", {k: v for k, v in spec.items() if k != "native_lock_function"})
            code = ("import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
                    "runpy.run_module('ab_b.qualification',run_name='__main__')")
            command = [str(python), "-I", "-B", "-c", code, str(Path(qualification_modules)),
                       str(root / "RUN_SPEC.json"), str(root), str(scene / "environment/src"),
                       str(scene / "environment/model/human_env.xml"), str(teacher_manifest.parent),
                       str(heads.parent)]
            supervise(command, env, root, spec["run_id"], spec["deadline_monotonic"])
            matrix = read(root / "MATRIX.json")
    except Exception as exc:
        failure = {"phase": phase, "type": type(exc).__name__, "message": str(exc)[:320]}
    finally:
        signal.alarm(0)

    files = sorted(p for p in root.iterdir() if p.is_file())
    members = [{"path": p.name, **proof(p)} for p in files]
    archive = working / spec["archive_name"]
    # GNU tar adds a header/padding and at most a 10 KiB end record.
    ceiling = sum(512 + ((m["bytes"] + 511) // 512) * 512 for m in members) + 10240
    if ceiling > spec["evidence_cap_bytes"] or any(p.is_symlink() or len(p.name.encode()) > 100 for p in files):
        raise RuntimeError("archive member/cap mismatch")
    pending = archive.with_suffix(".partial")
    with tarfile.open(pending, "x", format=tarfile.USTAR_FORMAT) as tar:
        for path in files:
            tar.add(path, arcname=path.name, recursive=False)
    if pending.stat().st_size > spec["evidence_cap_bytes"]:
        raise RuntimeError("archive bytes exceeded the frozen cap")
    pending.rename(archive)
    counts = read(root / "BUDGET.json") if (root / "BUDGET.json").is_file() else None
    receipt = dict(run_id=spec["run_id"], status=matrix["status"] if matrix else "B01_NATIVE_QUALIFICATION_FAILED",
                   matrix=matrix, failure=failure, counts=counts,
                   archive={"name": archive.name, **proof(archive), "members": members},
                   active_seconds=time.monotonic() - started, automatic_replay=False)
    write(working / spec["result_name"], receipt)


def original_roots(project, seeds):
    import numpy as np
    directory = project / "runs/paper_sampler_20261012/initial_states"
    paths = sorted(directory.glob("*.npz"))
    if len(paths) != 100 or {int(p.stem) for p in paths}.intersection(seeds):
        raise ValueError("cannot establish separation from the 100 retained evaluation roots")
    result = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as value:
            digest = hashlib.sha256()
            for key in sorted(value.files):
                array = value[key]
                for field in (key, str(array.dtype), repr(array.shape)):
                    digest.update(field.encode())
                digest.update(np.ascontiguousarray(array).tobytes())
            result.add(digest.hexdigest())
    if len(result) != 100:
        raise ValueError("original reset identity is not unique")
    return sorted(result)


def prepare(project, folder):
    from safetensors.torch import load_file
    # Local research package for the stable tensor identity. No constructor or CUDA use.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from research.ab_b.native_policy import encoder_tensor_digest

    reports = Path(__file__).resolve().parents[2] / "reports/ab_b/B01"
    predecessor = read(reports / "CLOUD_PREFLIGHT_001.json")
    if (predecessor["terminal"]["state"], predecessor["terminal"]["result"]["status"]) != (
            "COMPLETE", "B01_CLOUD_INPUTS_AND_IMPORTS_PASS"):
        raise ValueError("bound original-runtime CPU preflight is unaccepted")
    spec = predecessor["spec"].copy()
    old = read(project / ".runtime/ab_a_cloud/ab_a_a02_native_20261110_005/SAVE_ATTEMPT.json")
    spec["native_lock_function"] = old["spec"]["native_lock_function"]
    export = read(project / "reports/standalone_fte_20261017/EXPORT.json")["files"]
    encoder = project / "data/standalone_fte_20261017/encoder.safetensors"
    if proof(encoder) != export["encoder.safetensors"]:
        raise ValueError("local standalone encoder changed")
    g05 = read(project / "reports/deployment_direction_20261003/G05_PROTOCOL.json")["teacher"]
    if g05["weights_sha256"] != spec["teacher_sha256"]:
        raise ValueError("teacher pin differs")
    case_seeds = list(range(930011201, 930011209))
    observed = read(reports / "REAL_FTE6_CONTINUATION.json")
    if observed["accumulated_native_rehearsal_controls"] != 84:
        raise ValueError("physical cost prefix changed")
    spec.update(run_id=RUN_ID, result_name=OUT, archive_name=ARCHIVE, active_seconds=2100,
                latest_compute_start_utc=(datetime.now(timezone.utc) + timedelta(hours=3)).isoformat(),
                teacher_files=g05["files"], encoder_tensor_sha256=encoder_tensor_digest(load_file(str(encoder))),
                cases=[dict(id=i, reset_seed=seed, query_seed=seed+1000000,
                            arm="ddim25" if i <= 4 else "fte6", fte_seed=None if i <= 4 else 6101 if i <= 6 else 6102,
                            partition="engineering_only_never_train_validate_or_confirm")
                       for i, seed in enumerate(case_seeds, 1)],
                forbidden_reset_sha256=original_roots(project, case_seeds), branch_controls=23,
                capture_xy_m=[.24, 0.], action_bounds_m=[[.075, -.17], [.39, .17]],
                accelerator="Tesla T4", min_free_bytes=8 * 1024**3, evidence_cap_bytes=MAX_BYTES,
                limits=dict(controls=512, physics_steps=25600, resets=8, renders=450, restores=17,
                            teacher_queries=32, teacher_nfe=800, fte_queries=32))
    inherited = {name: subprocess.check_output(
        ["git", "show", f"{ENV_COMMIT}:research/ab_a/{name}"], cwd=project).decode("utf8") for name in MODULES}
    sources = {name: Path(__file__).with_name(name).read_text(encoding="utf8") for name in WORKER_FILES}
    # Parent writes orchestration and sealed source; child explicitly imports
    # its own package in the already qualified isolated runtime.
    body = (
        "from datetime import datetime, timezone\nimport hashlib, json, os, sys, tempfile, subprocess\nfrom pathlib import Path\n"
        + inspect.getsource(read) + "\n" + inspect.getsource(write) + "\n" + inspect.getsource(proof) + "\n"
        + inspect.getsource(atomic_json) + "\n" + inspect.getsource(supervise) + "\n" + inspect.getsource(cloud_body) + "\n"
        + "with tempfile.TemporaryDirectory(prefix='ab-b-code-') as tmp:\n"
        + "    qualification_modules = Path(tmp)\n"
        + f"    for name, source in {inherited!r}.items():\n"
        + "        (qualification_modules / name).write_text(source, encoding='utf8')\n"
        + "    (qualification_modules / 'ab_b').mkdir()\n"
        + f"    for name, source in {sources!r}.items():\n"
        + "        (qualification_modules / 'ab_b' / name).write_text(source, encoding='utf8')\n"
        + "    sys.path.insert(0, str(qualification_modules))\n"
        + f"    cloud_body({spec!r})\n"
    )
    compile(body, REF, "exec")
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                    cells=[dict(cell_type="code", id="ab-b-native-001", execution_count=None,
                                metadata={}, outputs=[], source=body.splitlines(True))])
    folder.mkdir(exist_ok=False)
    write(folder / "notebook.ipynb", notebook)
    bound = dict(ref=REF, run_id=RUN_ID, version=1, sources=SOURCES, notebook=proof(folder / "notebook.ipynb"),
                 preflight=proof(reports / "CLOUD_PREFLIGHT_001.json"), source_commit=ENV_COMMIT,
                 sources_sha256={name: hashlib.sha256(body.encode()).hexdigest() for name, body in sources.items()},
                 spec={k: v for k, v in spec.items() if k != "native_lock_function"},
                 prior_controls=84, maximum_new_controls=416, maximum_total_controls=500,
                 authorization="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
                 additional_monetary_cost_usd=0, automatic_replay=False)
    write(folder / "FREEZE.json", bound)
    return {"status": "PREPARED", "ref": REF, "notebook": bound["notebook"]}


def submit(project, folder):
    sys.path.append(str(project))
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api, normalized_quota
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType

    spec = read(folder / "FREEZE.json")
    destination = read(folder / "DRIVE_BINDING.json")
    if (destination["status"] != "AB_B_PRIVATE_DRIVE_FOLDER_VERIFIED" or not destination["folder_id"]
            or destination["run_id"] != RUN_ID or destination["cap_bytes"] != MAX_BYTES
            or destination["repo"] != "smartlotus/doastraforgpt"):
        raise ValueError("the separate B Drive relay route has not been verified")
    notebook = folder / "notebook.ipynb"
    if spec["ref"] != REF or spec["notebook"] != proof(notebook):
        raise ValueError("frozen native notebook drift")
    if any(p.exists() for p in (project / "STOP", folder / "STOP", folder / "SAVE_ATTEMPT.json")):
        raise RuntimeError("STOP or an existing provider submission")
    if datetime.now(timezone.utc) >= datetime.fromisoformat(spec["spec"]["latest_compute_start_utc"]):
        raise RuntimeError("the frozen submission window elapsed before Save")
    api = authenticated_api()
    for reference in SOURCES:
        slug, version = reference.rsplit("/", 1)
        if metadata(api, slug) != {"private": True, "version": int(version)}:
            raise ValueError("private input mount differs")
    with api.build_kaggle_client() as client:
        quota = normalized_quota(client.kernels.kernels_api_client.get_accelerator_quota_statistics())["gpuQuota"]
    total, used, reserved = [float(quota[k].removesuffix("s")) for k in
                             ("totalTimeAllowed", "timeUsed", "timeReserved")]
    if quota.get("isPayToScaleEnabled") is True or total - used - reserved < 2400:
        raise RuntimeError("free GPU quota cannot support the bound lease")
    absence = targeted_absence(api, REF, {"ref": "lotus30/doastra-ab-b-so100-preflight-20261110-001"})
    write(folder / "SAVE_ATTEMPT.json", dict(ref=REF, run_id=RUN_ID, at=datetime.now(timezone.utc).isoformat(),
                                             notebook=spec["notebook"], quota=quota, absence=absence,
                                             destination=proof(folder / "DRIVE_BINDING.json"), automatic_replay=False))
    req = ApiSaveKernelRequest()
    req.slug, req.new_title = REF, REF.split("/")[1]
    req.text = notebook.read_text(encoding="utf8")
    req.language, req.kernel_type, req.is_private = "python", "notebook", True
    req.enable_gpu, req.enable_tpu, req.enable_internet = True, False, False
    req.machine_shape, req.session_timeout_seconds = "NvidiaTeslaT4", 2400
    req.dataset_data_sources = SOURCES
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client, single_save_transport(client):
        result = client.kernels.kernels_api_client.save_kernel(req).to_dict()
    write(folder / "SAVE_RESPONSE.json", result)
    if result["versionNumber"] != 1 or result["ref"].removeprefix("/code/").lstrip("/") != REF:
        raise ValueError("exact provider Save requires reconciliation")
    return {k: result[k] for k in ("ref", "kernelId", "versionNumber")}


def bind_drive(project, folder):
    sys.path.insert(0, str(project))
    from drive_relay import DRIVE, MIME_FOLDER, drive_session, probe_folder

    destination = folder / "DRIVE_BINDING.json"
    if destination.exists() or any(p.exists() for p in (project / "STOP", folder / "STOP")):
        raise RuntimeError("STOP or existing private Drive binding")
    if not (folder / "FREEZE.json").is_file():
        raise RuntimeError("freeze the B01 compute inputs before binding the destination")
    repo = "smartlotus/doastraforgpt"
    privacy = subprocess.check_output(["gh", "repo", "view", repo, "--json", "isPrivate", "--jq", ".isPrivate"])
    if privacy.strip() != b"true":
        raise RuntimeError("the confirmed relay repository is not private")
    d = drive_session(project)
    name = "doastra-ab-b-20261110"
    with d.request("GET", "https://www.googleapis.com/drive/v3/about",
                   params={"fields": "storageQuota(limit,usage)"}) as response:
        quota = response.json().get("storageQuota", {})
    remaining = int(quota["limit"]) - int(quota["usage"]) if quota.get("limit") else None
    if remaining is not None and remaining < MAX_BYTES:
        raise RuntimeError("the existing private Drive quota is insufficient")
    with d.request("GET", DRIVE, params={"q": f"trashed = false and name = '{name}' and mimeType = '{MIME_FOLDER}'",
                                        "fields": "nextPageToken,files(id,name)", "pageSize": 10}) as response:
        found = response.json()
    ids = [x["id"] for x in found["files"]]
    if len(ids) > 1 or found.get("nextPageToken"):
        raise RuntimeError("ambiguous B Drive folder identity")
    created = False
    if not ids:
        write(folder / "DRIVE_FOLDER_INTENT.json", {"name": name, "run_id": RUN_ID,
                                                    "at": datetime.now(timezone.utc).isoformat()})
        with d.request("POST", DRIVE, params={"fields": "id,name"},
                       json={"name": name, "mimeType": MIME_FOLDER}) as response:
            ids = [response.json()["id"]]
        created = True
    meta = probe_folder(d, ids[0], name)
    result = dict(status="AB_B_PRIVATE_DRIVE_FOLDER_VERIFIED", run_id=RUN_ID, folder_id=ids[0], name=name,
                  cap_bytes=MAX_BYTES, repo=repo, meta=meta, created=created, remaining_bytes=remaining,
                  observed_utc=datetime.now(timezone.utc).isoformat())
    write(destination, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "bind-drive", "submit"))
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    project, folder = args.project_root.resolve(strict=True), args.folder.resolve()
    if folder != project / ".runtime/ab_b_local_20261110/cloud_native_001":
        parser.error("use the exact isolated B01 attempt path")
    try:
        outcome = {"prepare": prepare, "bind-drive": bind_drive, "submit": submit}[args.operation](project, folder)
    except Exception as exc:
        if args.operation != "bind-drive":
            raise
        # A network error can include OAuth request metadata.
        print(json.dumps(dict(status="B_DRIVE_BINDING_FAILED", type=type(exc).__name__,
                              code=getattr(getattr(exc, "response", None), "status_code", None))))
        raise SystemExit(1) from None
    print(json.dumps(outcome, indent=2))
