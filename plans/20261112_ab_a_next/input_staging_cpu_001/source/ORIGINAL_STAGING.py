"""Cloud-only A02 interface staging, scoped pause supervision and evidence export."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time

from a02_cloud_native import digest, exact_file, write_json
from a02_cloud_runtime import setup


CAP = 128 * 1024**2
MIN_FREE = 12 * 1024**3
HEADS = {"features.json"} | {
    name for seed in (6101, 6102) for name in
    (f"head_{seed}.safetensors", f"head_config_{seed}.json", f"action_stats_{seed}.json")
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(path, pin):
    if path.stat().st_size != pin["bytes"] or digest(path) != pin["sha256"]:
        raise ValueError(f"Input byte identity differs: {path.name}")


def safe_name(name):
    value = PurePosixPath(name)
    if not name or value.is_absolute() or ".." in value.parts or "\\" in name:
        raise ValueError("Unsafe evidence or input member")
    return value


def guard(evidence, deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("A02 cumulative active deadline expired")
    if (Path("/kaggle/working") / "STOP").exists():
        raise RuntimeError("Global cloud STOP blocks further work")
    if shutil.disk_usage(evidence).free < MIN_FREE:
        raise RuntimeError("A02 cloud free-space reserve exhausted")
    if sum(p.stat().st_size for p in evidence.rglob("*") if p.is_file()) > CAP:
        raise RuntimeError("A02 evidence cap exceeded")


def stage_encoder(inputs, bound, processors):
    """Hash every archive member; materialize only the accepted encoder."""
    archive = exact_file(inputs, bound["name"], bound["sha256"])
    check(archive, bound)
    rows = bound["files"]
    expected = {row["name"]: row for row in rows}
    if len(rows) != 4 or len(expected) != 4 or "encoder.safetensors" not in expected:
        raise ValueError("Expected the accepted four-member FTE archive")
    with tarfile.open(archive, "r:gz") as stream:
        seen = set()
        for member in stream:
            safe_name(member.name)
            if (not member.isfile() or member.name in seen or member.name not in expected
                    or member.size != expected[member.name]["bytes"] or member.size > CAP):
                raise ValueError("FTE archive inventory differs")
            seen.add(member.name)
            hasher = hashlib.sha256()
            with stream.extractfile(member) as source:
                if member.name == "encoder.safetensors":
                    with (processors / member.name).open("xb") as target:
                        while block := source.read(1024**2):
                            hasher.update(block)
                            target.write(block)
                else:
                    while block := source.read(1024**2):
                        hasher.update(block)
            if hasher.hexdigest() != expected[member.name]["sha256"]:
                raise ValueError("FTE archive member hash differs")
        if seen != set(expected):
            raise ValueError("FTE archive has missing members")


def stage_inputs(spec, inputs, evidence, teacher_manifest):
    processors, heads = evidence / "inputs/processors", evidence / "inputs/heads"
    processors.mkdir(parents=True)
    heads.mkdir()
    teacher_rows = read(teacher_manifest)["files"]
    indexed = {row["path"]: row for row in teacher_rows}
    selected = {name: pin for name, pin in spec["processor_pins"].items() if name != "encoder.safetensors"}
    if len(indexed) != len(teacher_rows) or len(selected) != 5 or not selected.keys() <= indexed.keys():
        raise ValueError("Five frozen processor files are missing or ambiguous")
    for name, row in selected.items():
        if safe_name(name).name != name or row["bytes"] > 4 * 1024**2:
            raise ValueError("Unexpected processor member")
        if any(indexed[name][key] != row[key] for key in ("bytes", "sha256")):
            raise ValueError(f"Teacher manifest processor pin differs: {name}")
        source = teacher_manifest.with_name(name)
        check(source, row)
        shutil.copyfile(source, processors / name)
        check(processors / name, row)
    stage_encoder(inputs, spec["input_archive"], processors)
    check(processors / "encoder.safetensors", spec["processor_pins"]["encoder.safetensors"])
    manifest = exact_file(inputs, "AB_A_FTE_MANIFEST.json", spec["heads_manifest"]["sha256"])
    check(manifest, spec["heads_manifest"])
    head_spec = read(manifest)
    if (set(head_spec["files"]) != HEADS or head_spec["files"] != spec["head_pins"]
            or head_spec["teacher"]["sha256"] != spec["runtime"]["teacher_sha256"]):
        raise ValueError("Head inventory or source teacher differs")
    for name, row in head_spec["files"].items():
        source = manifest.with_name(name)
        check(source, row)
        shutil.copyfile(source, heads / name)
        check(heads / name, row)
    shutil.copyfile(manifest, heads / manifest.name)
    check(heads / manifest.name, spec["heads_manifest"])
    return processors, heads


def verify_modules(source_root, pins):
    for name, pin in pins.items():
        relative = safe_name(name)
        path = source_root.joinpath(*relative.parts)
        if not path.resolve().is_relative_to(source_root.resolve()) or path.is_symlink():
            raise ValueError("Module source escaped frozen directory")
        expected = pin if isinstance(pin, str) else pin["sha256"]
        if digest(path) != expected:
            raise ValueError(f"Module source differs: {name}")


def supervise(python, env, source_root, spec_path, evidence, run_id, deadline):
    bootstrap = (
        "import runpy,sys;sys.path.insert(0,sys.argv[1]);"
        "sys.argv=['ab_a.native_interface',*sys.argv[2:]];"
        "runpy.run_module('ab_a.native_interface',run_name='__main__')"
    )
    base = [str(python), "-I", "-B", "-c", bootstrap, str(source_root), str(spec_path), str(evidence)]
    process = None
    streams = []

    def start(phase):
        stdout = (evidence / f"{phase.upper()}_STDOUT.txt").open("xb")
        stderr = (evidence / f"{phase.upper()}_STDERR.txt").open("xb")
        streams.extend((stdout, stderr))
        return subprocess.Popen([*base, phase], env=env, stdout=stdout, stderr=stderr)

    try:
        process = start("start")
        ready = evidence / "PAUSE_READY.json"
        while not ready.exists():
            guard(evidence, deadline)
            if process.poll() is not None:
                raise RuntimeError(f"Worker exited before STOP boundary: {process.returncode}")
            time.sleep(.25)
        boundary = read(ready)
        if boundary != dict(run_id=run_id, case=0, copy=1, branch_control=13, worker_pid=process.pid):
            raise ValueError("Unexpected scoped pause identity")
        request = dict(boundary, cause="prospective scoped A02 STOP rehearsal")
        write_json(evidence / "STOP.json", request)
        stop_deadline = min(deadline, time.monotonic() + 45)
        while process.poll() is None:
            guard(evidence, stop_deadline)
            time.sleep(.25)
        write_json(evidence / "START_RETURN.json", {"returncode": process.returncode})
        if process.returncode != 75:
            raise RuntimeError("Worker did not exit with a committed pause")
        paused = read(evidence / "PAUSED.json")
        if (paused["request"] != request or paused["worker_pid"] != process.pid
                or digest(evidence / "PAUSED_NATIVE.npz") != paused["checkpoint_sha256"]
                or digest(evidence / "PAUSED_CONTROLLER.json") != paused["controller_sha256"]):
            raise ValueError("Paused request, process or checkpoint differs")
        (evidence / "STOP.json").rename(evidence / "STOP_CONSUMED.json")
        previous_pid = process.pid
        process = start("resume")
        if process.pid == previous_pid:
            raise ValueError("Resume process identity was reused")
        write_json(evidence / "RESUME_PROCESS.json", dict(previous_pid=previous_pid,
            resumed_pid=process.pid, run_id=run_id, checkpoint_sha256=paused["checkpoint_sha256"],
            controller_sha256=paused["controller_sha256"]))
        while process.poll() is None:
            guard(evidence, deadline)
            time.sleep(.25)
        write_json(evidence / "RESUME_RETURN.json", {"returncode": process.returncode})
        if process.returncode != 0:
            raise RuntimeError(f"Resumed worker failed: {process.returncode}")
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        for stream in streams:
            stream.close()


def archive_evidence(evidence, working, run_id):
    target = working / f"{run_id}.tar.gz"
    manifest = []
    with target.open("xb") as raw, tarfile.open(fileobj=raw, mode="w:gz") as archive:
        for path in sorted(evidence.rglob("*")):
            if path.is_symlink():
                raise ValueError("Evidence contains a symbolic link")
            if not path.is_file():
                continue
            name = path.relative_to(evidence).as_posix()
            safe_name(name)
            manifest.append(dict(name=name, bytes=path.stat().st_size, sha256=digest(path)))
            archive.add(path, arcname=name, recursive=False)
    sha = digest(target)
    final = working / f"doastra_{run_id}_{sha[:16]}.tar.gz"
    if final.exists():
        raise FileExistsError("Reconcile existing interface archive")
    target.rename(final)
    return dict(name=final.name, bytes=final.stat().st_size, sha256=sha, files=manifest)


def compact(path, value):
    payload = json.dumps(value, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(payload) > 256 * 1024:
        raise ValueError("Compact interface result or receipt exceeds 256 KiB")
    temporary = path.with_suffix(".part")
    with temporary.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def cloud_job(spec, source_root):
    working, inputs = Path("/kaggle/working"), Path("/kaggle/input")
    run_id = spec["run_id"]
    if safe_name(run_id).name != run_id:
        raise ValueError("Expected a single-component run identity")
    evidence = working / run_id
    evidence.mkdir()  # Existing attempts must be reconciled, never replayed.
    started = time.monotonic()
    deadline = started + 3300
    stage = "setup"
    result = dict(run_id=run_id, status="CODE_NOT_QUALIFIED", automatic_replay=False, a03_open=False)
    old = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("A02 cumulative deadline")))
    signal.alarm(3300)
    try:
        write_json(evidence / "ATTEMPT.json", dict(spec=spec, started_monotonic=started,
                   active_seconds=3300, automatic_replay=False))
        guard(evidence, deadline)
        verify_modules(Path(source_root), spec["modules"])
        with tempfile.TemporaryDirectory(prefix="ab-a-interface-") as folder:
            python, env, scene_root, teacher_manifest, _ = setup(spec["runtime"], Path(folder))
            guard(evidence, deadline)
            stage = "inputs"
            processors, heads = stage_inputs(spec, inputs, evidence, teacher_manifest)
            env = {key: value for key, value in env.items()
                   if not key.startswith(("PYTHON", "KAGGLE"))
                   and key not in {"DOASTRA_GDRIVE_OAUTH_JSON", "LD_PRELOAD", "KAGGLE_KEY", "KAGGLE_USERNAME"}}
            pins = spec["runtime"]["native_paths"]
            scene = exact_file(scene_root, pins["scene"]["name"], pins["scene"]["sha256"])
            env_source = exact_file(scene_root, pins["env"]["name"], pins["env"]["sha256"]).parent
            worker_spec = dict(spec, env_source=str(env_source), scene=str(scene), processors=str(processors),
                heads=str(heads), started_monotonic=started, deadline_monotonic=deadline, active_seconds=3300)
            spec_path = evidence / "WORKER_SPEC.json"
            write_json(spec_path, worker_spec)
            guard(evidence, deadline)
            stage = "worker"
            supervise(python, env, Path(source_root), spec_path, evidence, run_id, deadline)
            guard(evidence, deadline)
            matrix = read(evidence / "MATRIX.json")
            if matrix["status"] != "A02_NATIVE_INTERFACE_PASS_ENGINEERING_ONLY":
                raise ValueError("Worker matrix did not pass interface qualification")
            result["status"] = matrix["status"]
    except Exception as error:
        failure = dict(stage=stage, error_type=type(error).__name__, error=str(error)[:2000], automatic_replay=False)
        write_json(evidence / "FAILURE.json", failure)
        result["failure"] = failure
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        result["active_seconds"] = time.monotonic() - started
        for name, key in (("BUDGET.json", "counts"), ("MATRIX.json", "matrix")):
            path = evidence / name
            if path.exists() and path.stat().st_size <= 128 * 1024:
                try:
                    result[key] = read(path)
                except (ValueError, OSError):
                    result[key + "_unreadable"] = True
        encoded = json.dumps(result, allow_nan=False).encode()
        if len(encoded) > 256 * 1024:
            result.pop("matrix", None)
        compact(evidence / "AB_A_INTERFACE_RESULT.json", result)
        archive = archive_evidence(evidence, working, run_id)
        compact(working / "AB_A_INTERFACE_ARCHIVE_RECEIPT.json", dict(
            status="A02_INTERFACE_ARCHIVED_AWAITING_DRIVE", run_id=run_id, archive=archive,
            modules=spec["modules"], result_status=result["status"], automatic_replay=False))
        compact(working / "AB_A_INTERFACE_RESULT.json", result)
    return result
