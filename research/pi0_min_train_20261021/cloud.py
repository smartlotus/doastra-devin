"""Finite pi0 bootstrap in an isolated VM directory; existing Drive/venv methods."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request


def run(config_path):
    cfg = json.loads(Path(config_path).read_text())
    root = Path(cfg["work"])
    root.mkdir(exist_ok=False)
    spec = importlib.util.spec_from_file_location("pi0_bootstrap_drive", cfg["transport_path"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    api = mod.DriveAPI(mod.ShortAuth(cfg["access_path"]))
    store = mod.Store(api, private=root / ".private/transport")
    store.bind_namespace(cfg["namespace"], "pi0")
    result = {"status": "BOOTSTRAP_NOT_STARTED", "actual_pi0_optimizer_updates": 0}
    package = root / "package"
    package.mkdir()

    def state(phase, **kw):
        mod.save(root / "STATE.json", dict(phase=phase, observed_wall=time.time(), **kw))

    def fetch(ref, target):
        with target.open("xb") as out:
            api.verify_bytes(ref["file_id"], ref["sha256"], ref["bytes"], output=out)
        if target.stat().st_size != ref["bytes"]: raise ValueError("Input byte count differs")

    def extract(archive, destination):
        with tarfile.open(archive) as tf:
            for member in tf.getmembers():
                path = Path(member.name)
                if path.is_absolute() or ".." in path.parts or not member.isfile():
                    raise ValueError("Archive requires ordinary relative files")
                target = destination / path
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest)

    def execute(args, name, cwd=root, env=None):
        state(name)
        with (root / (name + ".log")).open("xb") as stream:
            subprocess.run(list(map(str, args)), cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def commit(path, name):
        return store.put(path, "pi0", "pi0-r2-" + name + "-" + mod.digest(path)["sha256"],
                         mod.digest(path)["sha256"], path.stat().st_size)

    try:
        state("PROVIDER_PROBE")
        probe = root / "probe.json"
        mod.save(probe, dict(task="PI0-MIN-TRAIN-R2", endpoint=cfg["endpoint"]))
        mod.save(root / "PROVIDER_PROBE.json", commit(probe, "probe"))
        if sys.version_info[:2] != (3,13): raise RuntimeError("Existing reusable wheelhouse requires CPython3.13")
        if shutil.disk_usage(root).free < 65*1024**3: raise RuntimeError("Insufficient real VM disk for base/env/all checkpoints")
        import psutil
        if psutil.virtual_memory().available < 38*1024**3: raise RuntimeError("Insufficient actual host memory for strict native model loading")
        state("RESTORE_REAL_INPUT_BUNDLE")
        archive = root / "input.tar"
        fetch(cfg["bundle"], archive)
        extract(archive, package)
        if mod.digest(package / "CONTRACT.json")["sha256"] != cfg["contract_sha256"]:
            raise ValueError("Frozen contract bytes differ after extraction")
        shutil.copyfile(cfg["transport_path"], package / "drive_transport.py")
        mod.save(package / "NAMESPACE.json", cfg["namespace"])
        # Serialize namespace with exact published bytes supplied by controller.
        (package / "NAMESPACE.json").write_bytes(bytes.fromhex(cfg["namespace_bytes_hex"]))
        (package / ".private").mkdir(mode=0o700)
        shutil.copyfile(cfg["access_path"], package / ".private/access.json")
        state("RESTORE_EXISTING_WHEELHOUSE")
        environment = root / "environment.tar"
        fetch(cfg["environment"], environment)
        wheelhouse = root / "wheelhouse"
        wheelhouse.mkdir()
        extract(environment, wheelhouse)
        bootstrap = root / "pip-25.2-py3-none-any.whl"
        fetch(cfg["bootstrap"], bootstrap)
        supplements = root / "supplements.tar"
        fetch(cfg["supplements"], supplements)
        extra = root / "supplements"
        extra.mkdir()
        extract(supplements, extra)
        venv = root / "venv"
        execute([sys.executable,"-m","venv","--without-pip",venv], "CREATE_ISOLATED_ENV")
        py = venv / "bin/python"
        execute([sys.executable,"-m","pip","--python",py,"install","--no-index","--no-deps",bootstrap], "BOOTSTRAP_EXISTING_PIP")
        execute([py,"-m","pip","install","--no-index","--require-hashes","--find-links",wheelhouse/"wheels",
                 "-r",wheelhouse/"linux_requirements.lock"], "INSTALL_EXISTING_LOCK")
        wheels = sorted(extra.rglob("*.whl"))
        if wheels: execute([py,"-m","pip","install","--no-index","--no-deps",*wheels], "INSTALL_EXISTING_SUPPLEMENTS")
        env = dict(os.environ, PIP_CACHE_DIR=str(root/".private/pip_cache"), PYTHONDONTWRITEBYTECODE="1",
                   TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
        execute([py,"-m","pip","install","--no-deps",
                 "git+https://github.com/huggingface/transformers.git@dcddb970176382c0fcf4521b0c0e6fc15894dfe0",
                 "tokenizers==0.21.4","scipy==1.14.1"], "INSTALL_PINNED_PI_ONLY_OVERLAY", env=env)
        execute([py,"-m","pip","check"], "PI_ENV_PIP_CHECK")
        execute([py,"-m","pip","freeze","--all"], "PI_ENV_FREEZE")
        execute([py,"-B","-c","from research.pi0_min_train_20261021.core import verify_environment; print(verify_environment('.'))"],
                "VERIFY_PINNED_PI_ENVIRONMENT", cwd=package, env=dict(env,PYTHONPATH=str(package)))
        # Persist the reusable overlay wheels and exact source identity immediately.
        patch = root / "overlay_wheels"
        patch.mkdir()
        for wheel in (root/".private/pip_cache").rglob("transformers-4.53.3-*.whl"):
            shutil.copyfile(wheel, patch/wheel.name)
        execute([py,"-m","pip","download","--only-binary=:all:","--no-deps","--dest",patch,
                 "tokenizers==0.21.4","scipy==1.14.1"], "SAVE_PI_OVERLAY_WHEELS", env=env)
        if not list(patch.glob("transformers-4.53.3-*.whl")):
            raise RuntimeError("Exact installed VCS transformer wheel was not preserved")
        patch_archive = root / "PI_ENV_OVERLAY.tar"
        with tarfile.open(patch_archive,"x") as tf:
            for item in sorted(patch.iterdir()): tf.add(item,arcname="wheels/"+item.name,recursive=False)
            tf.add(root/"PI_ENV_FREEZE.log",arcname="environment.freeze",recursive=False)
            tf.add(package/"ENVIRONMENT_SOURCE_LOCK.json",arcname="source_lock.json",recursive=False)
        mod.save(root / "PI_ENVIRONMENT_PROVIDER.json", commit(patch_archive,"environment"))
        state("FETCH_EXACT_PUBLIC_PI0_BASE")
        target = package / "base/model.safetensors"
        expected = json.loads((package / "ASSET_REVISIONS.json").read_text())
        url = "https://huggingface.co/lerobot/pi0_base/resolve/" + expected["base_revision"] + "/model.safetensors"
        with urllib.request.urlopen(url,timeout=90) as response, target.open("xb") as stream:
            shutil.copyfileobj(response,stream,8*1024**2)
        if target.stat().st_size != expected["weight_bytes"] or mod.digest(target)["sha256"] != expected["weight_sha256"]:
            raise ValueError("Official pi0 base content mismatch")
        mod.save(root/"BASE_CONTENT_READBACK.json",dict(sha256=expected["weight_sha256"],bytes=target.stat().st_size))
        state("PI0_THREE_PLUS_ONE")
        execute([py,"-B","-m","research.pi0_min_train_20261021.entry","run","--root",package],
                "PI0_REAL_LOOP", cwd=package, env=dict(env,PYTHONPATH=str(package),CUBLAS_WORKSPACE_CONFIG=":4096:8"))
        result = json.loads((package/"LOOP_RESULT.json").read_text())
    except BaseException as exc:
        result = dict(status="PI0_TASK_FAILED",error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc(),
                      actual_pi0_optimizer_updates="UNKNOWN_UNTIL_CALL_JOURNAL_RECONCILIATION")
    finally:
        state("FINAL_PERSISTENCE")
        mod.save(root/"LOCAL_RESULT.json",result)
        final = root/"final_evidence.tar"
        with tarfile.open(final,"x") as tf:
            for item in sorted(root.glob("*.json")):
                if item.name != "STATE.json": tf.add(item,arcname=item.name,recursive=False)
            for item in sorted(root.glob("*.log")): tf.add(item,arcname=item.name,recursive=False)
            for pattern in ("*.json","*.log","provider_receipts/*.json","receipts/*.json"):
                for item in sorted(package.glob(pattern)):
                    tf.add(item,arcname="run/"+item.relative_to(package).as_posix(),recursive=False)
        try:
            receipt = commit(final,"final")
            mod.save(root/"FINAL_PROVIDER_RECEIPT.json",receipt)
            mod.save(root/"FINAL.json",dict(result,terminal_provider_commit=True))
        except BaseException as exc:
            mod.save(root/"PERSISTENCE_ERROR.json",dict(error_type=type(exc).__name__))
        state("FINISHED",local_status=result["status"])


if __name__ == "__main__": run(sys.argv[1])
