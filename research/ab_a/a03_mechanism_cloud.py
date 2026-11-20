"""Execute one frozen A03 shard and preserve its complete cloud evidence."""
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

from a02_cloud_native import exact_file, write_json
from a02_cloud_runtime import setup
from a02_interface_cloud import archive_evidence, check, compact, read, stage_inputs, verify_modules
from a03_baseline_cloud import install_scipy

RESULT = "AB_A_MECHANISM_RESULT.json"
RECEIPT = "AB_A_MECHANISM_ARCHIVE_RECEIPT.json"


def reconcile_result(spec, evidence, fallback):
    """Recover a compact disposition from committed evidence, without effects.

    A journal's existence identifies an attempted unit; it does not establish
    completion. Only committed worker RESULT/EPISODES rows establish outcomes.
    In particular, an unfinished gzip stream need never be opened or replayed.
    """
    planned = {unit["unit_id"]: unit for unit in spec["units"]}

    def bound(value):
        if any(value.get(key) != spec[key] for key in ("run_id", "binding")):
            raise ValueError("Foreign A03 evidence cannot be reconciled")
        return value

    def checked_rows(rows):
        result = {}
        for row in rows:
            unit_id = row.get("unit_id")
            if (unit_id not in planned or unit_id in result
                    or any(row.get(key) != value for key, value in planned[unit_id].items())
                    or row.get("status") not in {
                        "SUCCESS", "VALID_POLICY_FAILURE", "INVALID_INITIAL", "TECHNICAL_UNKNOWN", "NOT_RUN"}):
                raise ValueError("Unbound A03 episode evidence cannot be reconciled")
            result[unit_id] = row
        return result

    path = evidence / RESULT
    existing = bound(read(path)) if path.exists() else None
    if existing is not None and existing.get("contract_id") != spec["contract_id"]:
        raise ValueError("Foreign A03 result contract")
    result = dict(existing if existing is not None else fallback)
    rows = checked_rows(existing.get("episodes", [])) if existing is not None else {}
    prefix = evidence / "EPISODES.json"
    if existing is None and prefix.exists():
        rows = checked_rows(bound(read(prefix))["episodes"])
    budget_path = evidence / "BUDGET.json"
    budget = bound(read(budget_path)) if budget_path.exists() else None
    pending = budget.get("pending") if budget else None
    attempted = set()
    for unit_id in planned:
        if ((evidence / f"TRACE_{unit_id}.jsonl.gz").exists()
                or (isinstance(pending, str) and pending.startswith(unit_id+":"))):
            attempted.add(unit_id)
    # Preserve every saved outcome exactly. A current unit that lacks a saved
    # outcome stays UNKNOWN even when the pending reservation was just cleared.
    for unit_id, unit in planned.items():
        if unit_id in rows:
            continue
        unknown = unit_id in attempted
        rows[unit_id] = dict(**unit,
            status="TECHNICAL_UNKNOWN" if unknown else "NOT_RUN",
            attempt_status="TECHNICAL_UNKNOWN" if unknown else "NOT_RUN",
            termination_reason="CLOUD_EXIT_WITHOUT_COMMITTED_EPISODE" if unknown else None,
            controls=None if unknown else 0, native_controls=None if unknown else 0,
            first_success_control=None, full_success=None)
    result.update(run_id=spec["run_id"], binding=spec["binding"], contract_id=spec["contract_id"],
        episodes=[rows[unit["unit_id"]] for unit in spec["units"]],
        units_planned=len(planned), units_attempted=sum(row["status"] != "NOT_RUN" for row in rows.values()),
        whole_matrix_units_planned=288, whole_matrix_roots_planned=24,
        automatic_replay=False, a03_open=False)
    result["status_counts"] = {status: sum(row["status"] == status for row in rows.values())
                               for status in sorted({row["status"] for row in rows.values()})}
    if budget is not None:
        result["counts"] = budget
    roots_path = evidence / "ROOTS_MATERIALIZED.json"
    if "roots" not in result and roots_path.exists():
        result["roots"] = bound(read(roots_path))["roots"]
    # The cloud failure remains explicit while retaining any worker failure,
    # completed rows, roots and shadow comparisons already committed.
    if fallback.get("cloud_failure") is not None:
        result.update(status="A03_MECHANISM_SHARD_INCOMPLETE", cloud_failure=fallback["cloud_failure"])
    if any(row["status"] in {"TECHNICAL_UNKNOWN", "NOT_RUN"} for row in rows.values()):
        result["status"] = "A03_MECHANISM_SHARD_INCOMPLETE"
    return result


def guard(spec, evidence, deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("A03 shard active deadline reached")
    if (Path("/kaggle/working") / "STOP").exists() or (evidence / "STOP.json").exists():
        raise RuntimeError("A03 STOP prevents further work")
    if shutil.disk_usage(evidence).free < spec["min_free_bytes"]:
        raise RuntimeError("A03 cloud free-space reserve exhausted")
    if sum(path.stat().st_size for path in evidence.rglob("*") if path.is_file()) > spec["evidence_cap_bytes"]:
        raise RuntimeError("A03 shard evidence cap exhausted")


def cloud_job(spec, source_root):
    working, inputs = Path("/kaggle/working"), Path("/kaggle/input")
    evidence = working / spec["run_id"]
    evidence.mkdir()
    started = time.monotonic()
    deadline = started + spec["active_seconds"]
    stage = "setup"
    result = dict(run_id=spec["run_id"], binding=spec["binding"], contract_id=spec["contract_id"],
                  status="A03_MECHANISM_SHARD_INCOMPLETE", a03_open=False, automatic_replay=False)

    def timeout(*_):
        raise TimeoutError("A03 cumulative shard deadline")

    old = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(spec["active_seconds"])
    try:
        write_json(evidence / "ATTEMPT.json", spec)
        guard(spec, evidence, deadline)
        verify_modules(Path(source_root), spec["modules"])
        with tempfile.TemporaryDirectory(prefix="ab-a-mechanism-") as directory:
            python, env, scene_root, teacher_manifest, _ = setup(spec["runtime"], Path(directory))
            library = Path("/usr/local/nvidia/lib64/libEGL_nvidia.so.0")
            if spec["render_vendor"] != "NVIDIA" or not library.is_file():
                raise ValueError("Qualified NVIDIA renderer unavailable")
            icd = evidence / "NVIDIA_EGL.json"
            write_json(icd, dict(file_format_version="1.0.0", ICD=dict(library_path=str(library))))
            env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd)
            stage = "inputs"
            guard(spec, evidence, deadline)
            processors, heads = stage_inputs(spec, inputs, evidence, teacher_manifest)
            install_scipy(spec, python, env, evidence)
            # These exact arrays are already in the accepted baseline archive.
            # The current archive retains their manifest and durable pointer.
            calibration_root = Path(directory) / "calibration"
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
                started_monotonic=started, deadline_monotonic=deadline-30)
            path = evidence / "WORKER_SPEC.json"
            write_json(path, worker_spec)
            env = {key: value for key, value in env.items() if not key.startswith(("PYTHON", "KAGGLE"))
                   and key not in {"DOASTRA_GDRIVE_OAUTH_JSON", "LD_PRELOAD"}}
            bootstrap = ("import sys,runpy;sys.path.insert(0,sys.argv[1]);"
                "sys.argv=['ab_a.a03_mechanism_matrix',*sys.argv[2:]];"
                "runpy.run_module('ab_a.a03_mechanism_matrix',run_name='__main__')")
            stage = "worker"
            guard(spec, evidence, deadline)
            with (evidence / "WORKER_STDOUT.txt").open("xb") as stdout, \
                    (evidence / "WORKER_STDERR.txt").open("xb") as stderr:
                process = subprocess.run([str(python), "-I", "-B", "-c", bootstrap,
                    str(source_root), str(path), str(evidence)], env=env, stdout=stdout, stderr=stderr,
                    timeout=max(1, deadline-time.monotonic()-10))
            write_json(evidence / "WORKER_RETURN.json", dict(returncode=process.returncode))
            if (evidence / RESULT).exists():
                result = read(evidence / RESULT)
            if process.returncode != 0:
                raise RuntimeError(f"Mechanism worker exited{process.returncode}")
    except Exception as error:
        failure = dict(stage=stage, error_type=type(error).__name__, error=str(error)[:2000])
        write_json(evidence / "CLOUD_FAILURE.json", failure)
        result.update(status="A03_MECHANISM_SHARD_INCOMPLETE", cloud_failure=failure)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        result = reconcile_result(spec, evidence, result)
        result.update(active_seconds=time.monotonic()-started, automatic_replay=False, a03_open=False)
        compact(evidence / RESULT, result)
        archive = archive_evidence(evidence, working, spec["run_id"])
        if len(archive["files"]) > 128:
            raise ValueError("A03 shard archive inventory exceeds the frozen transport bound")
        compact(working / RESULT, result)
        compact(working / RECEIPT, dict(run_id=spec["run_id"], status="MECHANISM_ARCHIVED_AWAITING_DRIVE",
            archive=archive, modules=spec["modules"], result_status=result["status"], automatic_replay=False))
    return result
