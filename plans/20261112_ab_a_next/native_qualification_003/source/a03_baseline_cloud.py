"""Run the bounded six-arm baseline qualification inside Kaggle."""
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import urlopen

from a02_cloud_native import digest, exact_file, write_json
from a02_cloud_runtime import setup
from a02_interface_cloud import (archive_evidence, check, compact, guard, read,
                                 stage_inputs, verify_modules)

RESULT = "AB_A_BASELINE_RESULT.json"
RECEIPT = "AB_A_BASELINE_ARCHIVE_RECEIPT.json"


def install_scipy(spec, python, env, evidence):
    """Install and preserve one hash-pinned wheel in the cloud working volume."""
    pin = spec["scipy_wheel"]
    if urlsplit(pin["url"]).hostname != "files.pythonhosted.org":
        raise ValueError("Unexpected dependency wheel host")
    directory = evidence / "inputs/dependencies"
    directory.mkdir(parents=True)
    target = directory / pin["name"]
    if target.name != pin["name"] or not 0 < pin["bytes"] <= 40 * 1024**2:
        raise ValueError("Unexpected dependency wheel name or size")
    count = 0
    with urlopen(pin["url"], timeout=60) as response, target.open("xb") as stream:
        if urlsplit(response.url).hostname != "files.pythonhosted.org":
            raise ValueError("Dependency wheel redirected to another host")
        while block := response.read(1024**2):
            count += len(block)
            if count > pin["bytes"]:
                raise ValueError("Dependency wheel exceeded its frozen size")
            stream.write(block)
    check(target, pin)
    import sys
    subprocess.run([sys.executable, "-m", "pip", "--python", str(python), "install", "--quiet",
                    "--no-index", "--no-deps", str(target)], env=env, check=True, timeout=180)
    probe = subprocess.run([str(python), "-I", "-B", "-c",
        "import numpy,scipy;assert numpy.__version__=='2.2.6';assert scipy.__version__=='1.16.3';"
        "from scipy.signal import find_peaks,savgol_filter;print('SCIPY_PINNED_IMPORT_PASS')"],
        env=env, check=True, capture_output=True, text=True, timeout=60)
    write_json(evidence / "SCIPY_IMPORT.json", dict(status=probe.stdout.strip(),
        numpy="2.2.6", scipy="1.16.3", wheel={key: pin[key] for key in ("name", "bytes", "sha256")}))


def cloud_job(spec, source_root):
    working, inputs = Path("/kaggle/working"), Path("/kaggle/input")
    evidence = working / spec["run_id"]
    evidence.mkdir()
    started = time.monotonic()
    deadline = started + spec["active_seconds"]
    stage = "setup"
    result = dict(run_id=spec["run_id"], binding=spec["binding"], status="CODE_NOT_QUALIFIED",
                  a03_open=False, automatic_replay=False)

    def timeout(*_):
        raise TimeoutError("Baseline qualification cumulative deadline expired")

    old = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(spec["active_seconds"])
    try:
        write_json(evidence / "ATTEMPT.json", spec)
        guard(evidence, deadline)
        verify_modules(Path(source_root), spec["modules"])
        with tempfile.TemporaryDirectory(prefix="ab-a-baseline-") as directory:
            python, env, scene_root, teacher_manifest, _ = setup(spec["runtime"], Path(directory))
            if spec.get("render_vendor") == "NVIDIA":
                library = Path("/usr/local/nvidia/lib64/libEGL_nvidia.so.0")
                if not library.is_file():
                    raise FileNotFoundError("Frozen NVIDIA EGL library is unavailable")
                icd = evidence / "NVIDIA_EGL.json"
                write_json(icd, dict(file_format_version="1.0.0", ICD=dict(library_path=str(library))))
                env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)
            stage = "inputs"
            guard(evidence, deadline)
            processors, heads = stage_inputs(spec, inputs, evidence, teacher_manifest)
            stage = "dependencies"
            if "scipy_wheel" in spec:
                install_scipy(spec, python, env, evidence)
            guard(evidence, deadline)
            stage = "calibration_inputs"
            calibration_root = evidence / "inputs/calibration"
            calibration_root.mkdir()
            for row in spec["calibration_manifest"]["episodes"]:
                source = Path(source_root) / "calibration_inputs" / row["file"]
                check(source, row)
                target = calibration_root / row["file"]
                shutil.copyfile(source, target)
                check(target, row)
            pins = spec["runtime"]["native_paths"]
            scene = exact_file(scene_root, pins["scene"]["name"], pins["scene"]["sha256"])
            env_source = exact_file(scene_root, pins["env"]["name"], pins["env"]["sha256"]).parent
            worker_spec = dict(spec, scene=str(scene), env_source=str(env_source),
                processors=str(processors), heads=str(heads), calibration_root=str(calibration_root),
                started_monotonic=started, deadline_monotonic=deadline)
            path = evidence / "WORKER_SPEC.json"
            write_json(path, worker_spec)
            env = {key: value for key, value in env.items()
                   if not key.startswith(("PYTHON", "KAGGLE")) and key not in
                   {"DOASTRA_GDRIVE_OAUTH_JSON", "LD_PRELOAD"}}
            bootstrap = ("import sys,runpy;sys.path.insert(0,sys.argv[1]);"
                         "sys.argv=['ab_a.a03_baseline_qualification',*sys.argv[2:]];"
                         "runpy.run_module('ab_a.a03_baseline_qualification',run_name='__main__')")
            guard(evidence, deadline)
            stage = "worker"
            with (evidence / "WORKER_STDOUT.txt").open("xb") as stdout, \
                    (evidence / "WORKER_STDERR.txt").open("xb") as stderr:
                process = subprocess.run([str(python), "-I", "-B", "-c", bootstrap,
                    str(source_root), str(path), str(evidence)], env=env, stdout=stdout, stderr=stderr,
                    timeout=max(1, deadline - time.monotonic()))
            write_json(evidence / "WORKER_RETURN.json", dict(returncode=process.returncode))
            if process.returncode != 0:
                raise RuntimeError(f"Baseline worker exited {process.returncode}")
            guard(evidence, deadline)
            result = read(evidence / RESULT)
            if result["status"] != "A03_BASELINE_QUALIFICATION_PASS_ENGINEERING_ONLY":
                raise ValueError("Baseline qualification matrix did not pass")
    except Exception as error:
        failure = dict(stage=stage, error_type=type(error).__name__, error=str(error)[:2000])
        write_json(evidence / "CLOUD_FAILURE.json", failure)
        result.update(status="CODE_NOT_QUALIFIED", failure=failure)
        for name, key in (("BUDGET.json", "counts"), ("WORKER_FAILURE.json", "worker_failure")):
            path = evidence / name
            if path.exists() and path.stat().st_size <= 128 * 1024:
                result[key] = read(path)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        result.update(active_seconds=time.monotonic()-started, a03_open=False, automatic_replay=False)
        compact(evidence / RESULT, result)
        archive = archive_evidence(evidence, working, spec["run_id"])
        compact(working / RESULT, result)
        compact(working / RECEIPT, dict(run_id=spec["run_id"], status="BASELINE_ARCHIVED_AWAITING_DRIVE",
            archive=archive, modules=spec["modules"], result_status=result["status"], automatic_replay=False))
    return result
