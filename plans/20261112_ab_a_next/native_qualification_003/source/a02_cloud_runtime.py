"""Restore the pinned native runtime and run a bounded A02 workload in Kaggle."""

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile

from a02_cloud_native import digest, exact_file, run_probe, write_json


def worker_args(python, code, *arguments, module_dir=None):
    directory = Path(module_dir) if module_dir is not None else Path(__file__).resolve().parent
    bootstrap = ("import json,sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);"
                 "import a02_cloud_native as worker;from a02_cloud_native import run_probe;"
                 "assert Path(worker.__file__).resolve()==Path(sys.argv[1]).resolve()/'a02_cloud_native.py';")
    return [python, "-I", "-B", "-c", bootstrap + code, str(directory), *arguments]


def unpack(archive, destination):
    destination.mkdir()
    with tarfile.open(archive, "r:") as stream:
        seen = set()
        for member in stream.getmembers():
            name = PurePosixPath(member.name)
            if (not member.isfile() or name.is_absolute() or ".." in name.parts
                    or "\\" in member.name or member.name in seen):
                raise ValueError("The cloud input archive has an unexpected member")
            seen.add(member.name)
        stream.extractall(destination, filter="data")


def checked_archive(inputs, name, bound, destination):
    source = exact_file(inputs, name, bound["sha256"])
    if source.stat().st_size != bound["bytes"]:
        raise ValueError("The cloud archive size differs")
    unpack(source, destination)
    return destination


def command(args, env, seconds):
    subprocess.run(list(map(str, args)), check=True, timeout=seconds, env=env)


def setup(spec, scratch):
    inputs = Path("/kaggle/input")
    training = exact_file(inputs, "manifest.json", spec["environment_manifest_sha256"]).parent
    native = checked_archive(inputs, "native.tar.bin", spec["native_environment"], scratch / "native")
    manifest = native / "manifest.json"
    if digest(manifest) != spec["native_environment"]["manifest_sha256"]:
        raise ValueError("The native environment manifest differs")
    for row in json.loads(manifest.read_bytes())["assets"]:
        relative = PurePosixPath(row["path"])
        if relative.is_absolute() or ".." in relative.parts or "\\" in row["path"]:
            raise ValueError("Unexpected native environment path")
        path = native.joinpath(*relative.parts)
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError("A native wheel or lock differs")
    source = checked_archive(inputs, "NATIVE_PACKET.tar.bin", spec["native_packet"], scratch / "source")
    packet_manifest = exact_file(inputs, "NATIVE_MANIFEST.json", spec["native_packet"]["manifest_sha256"])
    rows = json.loads(packet_manifest.read_bytes())["files"]
    # Only the byte-identical simulator source and meshes enter the A02 runtime.
    for name, row in rows.items():
        if not name.startswith("environment/"):
            continue
        path = source / name
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError("A native model or source member differs")
    teacher_manifest = exact_file(inputs, "AB_A_INPUT_MANIFEST.json", spec["teacher_manifest_sha256"])
    for row in json.loads(teacher_manifest.read_text(encoding="utf-8-sig"))["files"]:
        name = row["path"]
        if Path(name).name != name or "\\" in name:
            raise ValueError("Unexpected teacher member")
        path = teacher_manifest.with_name(name)
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError("A teacher bundle member differs")
    teacher = teacher_manifest.with_name("model.safetensors")
    if digest(teacher) != spec["teacher_sha256"]:
        raise ValueError("The teacher weight identity differs")
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("PYTHON", "KAGGLE_USER_SECRETS"))
           and key not in ("DOASTRA_GDRIVE_OAUTH_JSON", "LD_PRELOAD")}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PIP_NO_INDEX="1",
               HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", MUJOCO_GL="egl",
               CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    venv = scratch / "venv"
    command([sys.executable, "-I", "-m", "venv", "--without-pip", venv], env, 120)
    python = venv / "bin/python"
    command([sys.executable, "-m", "pip", "--python", python, "install", "--quiet",
             "--no-index", "--require-hashes", "--find-links", training / "wheels",
             "-r", training / "linux_requirements.lock"], env, 1200)
    # Reuse the original ACT compatibility transform, with its source pinned in
    # the prepared notebook, to retain the original training fsspec version.
    namespace = {}
    exec(spec["native_lock_function"], namespace)
    derived = scratch / "native_compatible.lock"
    derived.write_text(namespace["native_lock_without_fsspec"]((native / "requirements.lock").read_text()))
    command([sys.executable, "-m", "pip", "--python", python, "install", "--quiet",
             "--no-index", "--no-deps", "--require-hashes", "--find-links", native, "-r", derived], env, 240)
    command([sys.executable, "-m", "pip", "--python", python, "check"], env, 60)
    return python, env, source, teacher_manifest, teacher


def main(spec):
    working = Path("/kaggle/working")
    status_path = working / "AB_A_COMPUTE_STATUS.json"
    if status_path.exists():
        raise FileExistsError("Reconcile the existing cloud workload")
    write_json(status_path, {"run_id": spec["run_id"], "status": "SETUP", "automatic_replay": False})
    def deadline(*_):
        raise TimeoutError("A02 cloud workload exceeded its frozen time limit")
    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(spec["work_seconds"])
    phase = "setup"
    try:
        if shutil.disk_usage(working).free < 12 * 1024**3:
            raise RuntimeError("Insufficient cloud runtime space")
        with tempfile.TemporaryDirectory(prefix=spec["run_id"]) as folder:
            scratch = Path(folder)
            python, env, source, manifest, model = setup(spec, scratch)
            phase = "imports"
            check = (
                "import hashlib,json,sys;from pathlib import Path;import importlib.metadata as md;"
                "import torch,torchvision,mujoco,cv2,gymnasium;"
                "from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy;"
                "assert mujoco.__version__=='3.3.7';"
                "assert hashlib.sha256((Path(mujoco.__file__).parent/'libmujoco.so.3.3.7').read_bytes()).hexdigest()=="
                + repr(spec["mujoco_library_sha256"]) + ";"
                "assert md.version('fsspec')=='2026.2.0';"
                "print(json.dumps(dict(status='A02_NATIVE_IMPORT_PASS',mujoco=mujoco.__version__,"
                "torch=torch.__version__,model_queries=0,native_controls=0)))"
            )
            command(worker_args(python, check), env, 120)
            if spec["mode"] == "preflight":
                if spec.get("verify_adjacent_inputs"):
                    phase = "adjacent_inference_preflight"
                    code = "worker.write_json(Path(sys.argv[3]),worker.preflight_adjacent_inputs(Path(sys.argv[2])))"
                    command(worker_args(python, code, str(manifest),
                            str(working / "AB_A_ADJACENT_PREFLIGHT.json")), env, 180)
                write_json(working / "AB_A_ENV_PREFLIGHT.json", {
                    "status": "A02_NATIVE_IMPORT_PASS", "run_id": spec["run_id"],
                    "mujoco_library_sha256": spec["mujoco_library_sha256"],
                    "environment_manifest_sha256": spec["environment_manifest_sha256"],
                    "native_environment": spec["native_environment"],
                    "native_packet": spec["native_packet"],
                    "worker_module_sha256": digest(Path(__file__).with_name("a02_cloud_native.py")),
                    "child_worker_entry": "EXPLICIT_MODULE_DIRECTORY_IMPORT_PASS",
                    "model_constructions": 0, "model_queries": 0, "native_controls": 0,
                    "automatic_replay": False,
                })
            else:
                phase = "native_probe"
                evidence = working / spec["run_id"]
                evidence.mkdir()
                spec = {**spec, "info_from_teacher": True,
                        "progress_path": str(working / "AB_A_WORK_PROGRESS.json")}
                code = "spec,*paths=json.loads(sys.argv[2]);run_probe(spec,*map(Path,paths))"
                command(worker_args(python, code,
                         json.dumps([spec, str(source), str(evidence), str(manifest), str(model)])), env, 480)
                phase = "archive"
                from act_drive_transport import make_archive
                target = working / (spec["run_id"] + ".tar.gz")
                files = make_archive(evidence, target)
                sha = digest(target)
                archive = working / f"doastra_{spec['run_id']}_{sha[:16]}.tar.gz"
                target.rename(archive)
                write_json(working / "AB_A_COMPUTE_RECEIPT.json", {
                    "status": "A02_COMPUTE_ARCHIVED_AWAITING_DRIVE", "run_id": spec["run_id"],
                    "archive": {"name": archive.name, "bytes": archive.stat().st_size, "sha256": sha, "files": files},
                    "automatic_replay": False,
                })
                shutil.copyfile(evidence / "AB_A_NATIVE_RESULT.json", working / "AB_A_NATIVE_RESULT.json")
        write_json(status_path, {"run_id": spec["run_id"], "status": "COMPLETE", "automatic_replay": False})
    except Exception as error:
        write_json(working / "AB_A_NATIVE_FAILURE.json", {
            "status": "A02_NOT_ACCEPTED", "run_id": spec["run_id"],
            "stage": phase, "error_type": type(error).__name__, "automatic_replay": False,
        })
        raise RuntimeError(f"A02 runtime failed at {phase}: {type(error).__name__}") from None
    finally:
        signal.alarm(0)
