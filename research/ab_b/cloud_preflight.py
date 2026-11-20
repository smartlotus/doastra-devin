"""One exact private Kaggle CPU preflight for relocated AB-B SO100 inputs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


REF = "lotus30/doastra-ab-b-so100-preflight-20261110-001"
ENV_COMMIT = "daaa7222d6baa31006d51ad7958983772680ddac"
SOURCES = [
    "lotus30/doastra-ab-a-g05-teacher-input-20261107-001/2",
    "lotus30/doastra-original-cp313-environment-20261024-v2/1",
    "lotus30/doastra-mx-native-environment-20261025-v1/1",
    "lotus30/doastra-smol-native-qual-input-20261101-028/1",
    "lotus30/doastra-ab-a-fte-heads-20261110-001/1",
]
MODULES = ("a02_cloud_native.py", "a02_cloud_runtime.py")
OUT = "AB_B_SO100_CPU_PREFLIGHT.json"


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def proof(path):
    with path.open("rb") as stream:
        return {"sha256": hashlib.file_digest(stream, "sha256").hexdigest(), "bytes": path.stat().st_size}


def cloud_body(spec):
    import signal
    import subprocess
    import tempfile
    from a02_cloud_native import digest, exact_file, write_json
    from a02_cloud_runtime import setup

    destination = Path("/kaggle/working") / spec["result"]
    counters = dict(controls=0, teacher_queries=0, fte_queries=0, updates=0)
    phase = "environment_restore"

    def timeout(*_):
        raise TimeoutError("B01 CPU preflight deadline")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(spec["active_seconds"])
    try:
        with tempfile.TemporaryDirectory(prefix="ab-b-so100-", dir="/kaggle/working") as temp:
            runtime = Path(temp)
            python, env, scene, teacher_manifest, _ = setup(spec, runtime)
            phase = "check_mounts"
            mounted = Path("/kaggle/input")
            head_manifest = exact_file(mounted, "AB_A_FTE_MANIFEST.json", spec["heads_manifest_sha256"])
            for name, expected in spec["head_files"].items():
                path = head_manifest.with_name(name)
                if digest(path) != expected["sha256"] or path.stat().st_size != expected["bytes"]:
                    raise ValueError("original FTE member drift")
            for name, expected in spec["so100_files"].items():
                path = scene / name
                if digest(path) != expected["sha256"] or path.stat().st_size != expected["bytes"]:
                    raise ValueError("original SO100 member drift")
            feature_schema = json.loads(head_manifest.with_name("features.json").read_bytes())
            teacher_schema = json.loads(teacher_manifest.with_name("info.json").read_bytes())["features"]
            if feature_schema != teacher_schema:
                raise ValueError("G05/FTE observation schemas differ")
            phase = "imports"
            code = (
                "import sys, hashlib, json; from pathlib import Path; "
                "import torch, mujoco, gymnasium, cv2; "
                "from diffusers import DDIMScheduler; "
                "from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy, DiffusionRgbEncoder; "
                "from lerobot.policies.factory import make_pre_post_processors; "
                "sys.path.insert(0, sys.argv[1]); import env_gym_ee; "
                "assert Path(env_gym_ee.__file__).resolve().parent==Path(sys.argv[1]); "
                "assert mujoco.__version__=='3.3.7'; "
                "assert hashlib.sha256((Path(mujoco.__file__).parent/'libmujoco.so.3.3.7').read_bytes()).hexdigest()==sys.argv[2]; "
                "print(json.dumps(dict(torch=torch.__version__, mujoco=mujoco.__version__, "
                "gymnasium=gymnasium.__version__, cv2=cv2.__version__)))"
            )
            completed = subprocess.run([python, "-I", "-B", "-c", code, str(scene / "environment/src"),
                                        spec["mujoco_library_sha256"]], env=env, capture_output=True, check=True, timeout=120)
            versions = json.loads(completed.stdout.splitlines()[-1])
            write_json(destination, dict(status="B01_CLOUD_INPUTS_AND_IMPORTS_PASS", run_id=spec["run_id"],
                                          exact_scene_files=len(spec["so100_files"]),
                                          exact_head_files=len(spec["head_files"]), versions=versions,
                                          teacher_manifest_sha256=spec["teacher_manifest_sha256"],
                                          heads_manifest_sha256=spec["heads_manifest_sha256"],
                                          counters=counters, automatic_replay=False))
    except Exception as exc:
        write_json(destination, dict(status="B01_CLOUD_PREFLIGHT_FAILED", run_id=spec["run_id"],
                                      phase=phase, error=type(exc).__name__,
                                      counters=counters, automatic_replay=False))
        raise
    finally:
        signal.alarm(0)


def prepare(project, folder):
    import inspect
    old = read(project / ".runtime/ab_a_cloud/ab_a_a02_native_20261110_005/SAVE_ATTEMPT.json")
    spec = {k: old["spec"][k] for k in ("teacher_manifest_sha256", "teacher_sha256",
            "environment_manifest_sha256", "native_environment", "native_packet",
            "mujoco_library_sha256", "native_lock_function")}
    assert old["dataset_sources"] == SOURCES[:4]
    packed = project / "reports/three_lines_completion_20261031/smolvla/recovery028/prepared028/input/NATIVE_MANIFEST.json"
    if proof(packed)["sha256"] != spec["native_packet"]["manifest_sha256"]:
        raise ValueError("SO100 packet manifest changed")
    so100 = {k: v for k, v in read(packed)["files"].items()
             if k.startswith("environment/src/") or k.startswith("environment/model/assets/")
             or k in ("environment/model/human_env.xml", "environment/model/so_arm100_leader.xml")}
    original = read(project / "plans/20261015_privileged_native_cut_feasibility/CONTRACT_FROZEN.json")
    named = {Path(k).name: v for k, v in original["native_resources"].items()}
    if len(so100) != 22 or any(named.get(Path(k).name) != v["sha256"] for k, v in so100.items()):
        raise ValueError("the mounted SO100 scene/source do not match the original")
    fte = read(project / "reports/standalone_fte_20261017/EXPORT.json")["files"]
    heads = {k: v for k, v in fte.items() if k.startswith(("head_", "action_stats_")) or k == "features.json"}
    if len(heads) != 7:
        raise ValueError("unexpected original heads manifest")
    spec.update(run_id=REF.split("/")[1], result=OUT, active_seconds=1800, so100_files=so100, head_files=heads,
                heads_manifest_sha256="c3143fda7447ef94ed46b782a8ec0f17e8528c26bbaf346ec21283f5842c9f9a")
    modules = {name: subprocess.check_output(
        ["git", "show", f"{ENV_COMMIT}:research/ab_a/{name}"], cwd=project).decode("utf8") for name in MODULES}
    source = inspect.getsource(cloud_body)
    code = ("import hashlib, json, sys, tempfile\nfrom pathlib import Path\n"
            "with tempfile.TemporaryDirectory(prefix='ab-b-code-') as tmp:\n"
            f"    for name, body in {modules!r}.items():\n"
            "        (Path(tmp) / name).write_text(body, encoding='utf8')\n"
            "    sys.path.insert(0, tmp)\n"
            + "".join("    " + line + "\n" for line in source.splitlines())
            + f"    cloud_body({spec!r})\n")
    compile(code, REF, "exec")
    notebook = dict(nbformat=4, nbformat_minor=5,
                    metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
                    cells=[dict(cell_type="code", id="ab-b-preflight-001", execution_count=None,
                                metadata={}, outputs=[], source=code.splitlines(True))])
    folder.mkdir(exist_ok=False)
    write(folder / "notebook.ipynb", notebook)
    intent = dict(ref=REF, sources=SOURCES, notebook=proof(folder / "notebook.ipynb"), runtime_commit=ENV_COMMIT,
                  module_sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in modules.items()},
                  spec={k: v for k, v in spec.items() if k != "native_lock_function"},
                  authorization="USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016",
                  scientific_calls=0, additional_monetary_cost_usd=0, automatic_replay=False)
    write(folder / "FREEZE.json", intent)
    return dict(status="PREPARED", ref=REF, notebook=intent["notebook"])


def submit(project, folder):
    sys.path.append(str(project))
    from research.b1_remaining_kaggle_20261025.batch_bridge import targeted_absence
    from research.b1_remaining_kaggle_20261025.dataset_transport import metadata
    from research.b1_remaining_kaggle_20261025.reference_dispatch import single_save_transport
    from research.kaggle_adapter_20261024.account import authenticated_api
    from kagglesdk.kernels.types.kernels_api_service import ApiSaveKernelRequest, KernelExecutionType

    freeze = read(folder / "FREEZE.json")
    if any(p.exists() for p in (project / "STOP", folder / "STOP", folder / "SAVE_ATTEMPT.json")):
        raise RuntimeError("STOP or existing Save intent")
    notebook = folder / "notebook.ipynb"
    if freeze["ref"] != REF or proof(notebook) != freeze["notebook"] or freeze["sources"] != SOURCES:
        raise ValueError("prepared B notebook or identity drift")
    api = authenticated_api()
    for ref in SOURCES:
        slug, version = ref.rsplit("/", 1)
        if metadata(api, slug) != {"private": True, "version": int(version)}:
            raise ValueError("an exact private input mount changed")
    absence = targeted_absence(api, REF, {"ref": "lotus30/doastra-ab-a-a02-native-cloud-20261110"})
    write(folder / "SAVE_ATTEMPT.json", dict(ref=REF, at=datetime.now(timezone.utc).isoformat(),
                                             notebook=freeze["notebook"], absence=absence,
                                             automatic_replay=False))
    req = ApiSaveKernelRequest()
    req.slug, req.new_title = REF, REF.split("/")[1]
    req.text = notebook.read_text(encoding="utf8")
    req.language, req.kernel_type, req.is_private = "python", "notebook", True
    req.enable_gpu = req.enable_tpu = req.enable_internet = False
    req.dataset_data_sources = SOURCES
    req.session_timeout_seconds = 2100
    req.kernel_execution_type = KernelExecutionType.SAVE_AND_RUN_ALL
    with api.build_kaggle_client() as client, single_save_transport(client):
        result = client.kernels.kernels_api_client.save_kernel(req).to_dict()
    write(folder / "SAVE_RESPONSE.json", result)
    if result["versionNumber"] != 1 or result["ref"].removeprefix("/code/").lstrip("/") != REF:
        raise ValueError("Reconcile the exact unexpected Save before taking any action")
    return {k: result[k] for k in ("ref", "kernelId", "versionNumber")}


def observe(project, folder):
    sys.path.append(str(project))
    from research.b1_remaining_kaggle_20261025.provider_snapshot import sdk_read
    from research.kaggle_adapter_20261024.account import authenticated_api
    from kagglesdk.kernels.types.kernels_api_service import (
        ApiGetKernelRequest, ApiGetKernelSessionStatusRequest, ApiListKernelSessionOutputRequest,
    )
    import requests

    def query(kind):
        value = kind()
        value.user_name, value.kernel_slug = REF.split("/")
        return value

    def code(notebook):
        return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]

    api = authenticated_api()
    saved = read(folder / "SAVE_RESPONSE.json")
    actual = sdk_read(api, "get_kernel", query(ApiGetKernelRequest))
    meta = actual.metadata
    if ((meta.ref, meta.id, meta.current_version_number) != (REF, saved["kernelId"], 1)
            or not meta.is_private or meta.enable_gpu
            or code(json.loads(actual.blob.source)) != code(read(folder / "notebook.ipynb"))):
        raise ValueError("saved B notebook identity or source changed")
    state = sdk_read(api, "get_kernel_session_status", query(ApiGetKernelSessionStatusRequest)).status.name
    receipt = dict(ref=REF, kernel_id=meta.id, version=1, state=state, source_verified=True,
                   observed_utc=datetime.now(timezone.utc).isoformat(), automatic_replay=False)
    if state not in {"COMPLETE", "ERROR", "CANCELLED", "CANCEL_ACKNOWLEDGED"}:
        return receipt
    index = query(ApiListKernelSessionOutputRequest)
    index.page_size = 10
    # The Windows native read shim accepts source/status, not output listing.
    with api.build_kaggle_client() as client:
        listing = client.kernels.kernels_api_client.list_kernel_session_output(index)
    if listing.next_page_token:
        raise ValueError("unexpected noncompact B01 output index")
    rows = {entry.file_name: entry for entry in listing.files or []}
    receipt["files"] = sorted(rows)
    if OUT in rows:
        with requests.get(rows[OUT].url, stream=True, timeout=(15, 30)) as response:
            response.raise_for_status()
            body = response.raw.read(65537, decode_content=True)
        if len(body) > 65536:
            raise ValueError("compact output bound exceeded")
        result = json.loads(body)
        if result["run_id"] != REF.split("/")[1] or any(result["counters"].values()):
            raise ValueError("result scope differs from the zero-call CPU preflight")
        path = folder / OUT
        if path.exists():
            if path.read_bytes() != body:
                raise ValueError("same saved output changed")
        else:
            with path.open("xb") as stream:
                stream.write(body)
        receipt["result"] = result
        receipt["result_file"] = proof(path)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("prepare", "submit", "observe"))
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--folder", type=Path, required=True)
    args = p.parse_args()
    project, folder = args.project_root.resolve(strict=True), args.folder.resolve()
    if folder != project / ".runtime/ab_b_local_20261110/cloud_preflight_001":
        p.error("use the exact isolated B01 attempt path")
    print(json.dumps({"prepare": prepare, "submit": submit, "observe": observe}[args.operation](project, folder), indent=2))
