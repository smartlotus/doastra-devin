"""Cloud-native eight-root A02 restore and STOP/resume qualification."""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
import signal
import tarfile
import tempfile

from a02_cloud_native import digest, exact_file, write_json


CONTROLS = 32
BRANCHES = 2
STOP_CONTROL = 16


def read(path):
    return json.loads(path.read_bytes())


def _observation_digest(observation):
    import numpy as np

    value = hashlib.sha256()
    for name in ("cam_top", "cam_side"):
        value.update(np.ascontiguousarray(observation[name]).tobytes())
    for name in ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"):
        value.update(float(observation[name]).hex().encode("ascii"))
    return value.hexdigest()


def _capture(env, observation):
    import copy
    import hashlib

    blob = env.data.__getstate__()
    return {
        "data": blob,
        "data_sha256": hashlib.sha256(blob).hexdigest(),
        "body_pos": env.model.body_pos.copy(),
        "body_quat": env.model.body_quat.copy(),
        "current_step": int(env.current_step),
        "max_steps": int(env.max_steps),
        "target_xy": copy.deepcopy(env.target_xy),
        "rng": copy.deepcopy(env.np_random.bit_generator.state),
        "observation_digest": _observation_digest(observation),
    }


def _restore(env, packet):
    import copy

    if hashlib.sha256(packet["data"]).hexdigest() != packet["data_sha256"]:
        raise ValueError("Native checkpoint bytes changed")
    cls = type(env.data)
    data = cls.__new__(cls)
    data.__setstate__(packet["data"])
    env.data = data
    env.model.body_pos[:] = packet["body_pos"]
    env.model.body_quat[:] = packet["body_quat"]
    env.current_step = packet["current_step"]
    env.max_steps = packet["max_steps"]
    env.target_xy = copy.deepcopy(packet["target_xy"])
    env.np_random.bit_generator.state = copy.deepcopy(packet["rng"])
    observation = env.get_observation()
    if _observation_digest(observation) != packet["observation_digest"]:
        raise ValueError("Restored native observation differs")
    return observation


def _action(control):
    import numpy as np

    return np.asarray((0.25, 0.0), dtype=np.float32)


def _branch(env_cls, scene, seed, output, root_index, branch_index, *, resume=False):
    import json

    env = env_cls(scene)
    try:
        observation, _ = env.reset(seed=seed)
        checkpoint = None
        trace = []
        start = 0
        if resume:
            with (output / "checkpoint.pkl").open("rb") as stream:
                checkpoint = pickle.load(stream)
            if (checkpoint["root_index"], checkpoint["branch_index"], checkpoint["seed"],
                    checkpoint["next_control"]) != (root_index, branch_index, seed, STOP_CONTROL):
                raise ValueError("Unexpected native STOP checkpoint identity")
            observation = _restore(env, checkpoint["packet"])
            trace = checkpoint["trace"]
            start = checkpoint["next_control"]
        else:
            packet = _capture(env, observation)
            if root_index == 0 and branch_index == 0:
                for control in range(STOP_CONTROL):
                    observation, _, terminated, truncated, _ = env.step(_action(control))
                    if terminated or truncated:
                        raise ValueError("Native qualification terminated before checkpoint")
                    trace.append(_observation_digest(observation))
                with (output / "checkpoint.pkl").open("wb") as stream:
                    pickle.dump({"root_index": root_index, "branch_index": branch_index,
                                 "seed": seed, "next_control": STOP_CONTROL,
                                 "packet": _capture(env, observation), "trace": trace}, stream,
                                protocol=pickle.HIGHEST_PROTOCOL)
                write_json(output / "CHECKPOINT.json", {
                    "status": "NATIVE_STOP_CHECKPOINT_WRITTEN", "root_index": root_index,
                    "branch_index": branch_index, "seed": seed, "next_control": STOP_CONTROL,
                    "controls_before_stop": STOP_CONTROL, "automatic_replay": False,
                })
                return 99
        for control in range(start, CONTROLS):
            observation, _, terminated, truncated, _ = env.step(_action(control))
            if terminated or truncated:
                raise ValueError("Native qualification terminated before 32 controls")
            trace.append(_observation_digest(observation))
        return {"root_index": root_index, "branch_index": branch_index,
                "seed": seed, "controls": len(trace),
                "trace_sha256": hashlib.sha256(json.dumps(trace, separators=(",", ":")).encode()).hexdigest(),
                "final_observation_sha256": trace[-1]}
    finally:
        env.close()


def run(spec, source_root, output, phase):
    import os
    import sys

    if not output.resolve().is_relative_to(Path("/kaggle/working")):
        raise ValueError("Native qualification must run in Kaggle working storage")
    if phase == "phase1":
        if output.exists():
            raise FileExistsError("Reconcile the existing native qualification")
        output.mkdir()
        write_json(output / "ATTEMPT.json", {"run_id": spec["run_id"], "phase": phase,
                                             "automatic_replay": False})
    elif not output.exists():
        raise FileNotFoundError("Native STOP checkpoint has no evidence directory")
    old = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError("A02 native budget expired")))
    signal.alarm(3300)
    try:
        native_root = Path("/kaggle/working/native_inputs")
        scene = next(native_root.rglob("human_env.xml"))
        env_module = next(native_root.rglob("env_gym_ee.py"))
        sys.path.insert(0, str(env_module.parent))
        os.environ["MUJOCO_GL"] = "egl"
        from env_gym_ee import PushT

        if phase == "phase1":
            first = _branch(PushT, scene, spec["roots"][0]["reset_seed"], output, 0, 0)
            if first != 99:
                raise ValueError("The first phase did not stop at control 16")
            return
        rows = []
        for root_index, root in enumerate(spec["roots"]):
            for branch_index in range(BRANCHES):
                resumed = root_index == 0 and branch_index == 0
                value = _branch(PushT, scene, root["reset_seed"], output, root_index, branch_index,
                               resume=resumed)
                if value == 99:
                    raise ValueError("Unexpected second-phase stop")
                rows.append(value)
        by_root = {}
        for row in rows:
            by_root.setdefault(row["root_index"], []).append(row)
        if any(len(items) != 2 or items[0]["trace_sha256"] != items[1]["trace_sha256"]
               for items in by_root.values()):
            raise ValueError("Restored branch diverged from the uninterrupted branch")
        result = {
            "run_id": spec["run_id"], "status": "A02_NATIVE_512_STOP_RESUME_PASS_ENGINEERING_ONLY",
            "roots": spec["roots"], "branches_per_root": BRANCHES, "controls_per_branch": CONTROLS,
            "native_controls": len(rows) * CONTROLS, "resets": len(rows), "native_restores": 1,
            "model_constructions": 0, "model_queries": 0, "optimizer_steps": 0,
            "stop_control": STOP_CONTROL, "fresh_resume_process": True, "branch_trace_equal": True,
            "source_sha256": spec["source_sha256"], "runtime_sources": spec["runtime_sources"],
            "rows": rows, "automatic_replay": False, "a03_open": False,
        }
        write_json(output / "AB_A_NATIVE_QUALIFICATION.json", result)
        write_json(output / "NATIVE_PROGRESS.json", {"status": result["status"],
                    "completed_controls": result["native_controls"], "automatic_replay": False})
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def cloud_job(spec, source_root):
    import os
    import subprocess
    import sys

    from act_drive_transport import make_archive
    from environment import prepare

    inputs, work = Path("/kaggle/input"), Path("/kaggle/working")
    environment = exact_file(inputs, "manifest.json", spec["environment_sha256"]).parent
    output = work / spec["run_id"]
    if output.exists() or (work / "STOP").exists():
        raise FileExistsError("Reconcile this native qualification attempt")
    with tempfile.TemporaryDirectory(prefix="ab-a-native-qualification-") as folder:
        scratch = Path(folder)
        native_environment = exact_file(inputs, "native.tar.bin", spec["native_environment"]["sha256"])
        if native_environment.stat().st_size != spec["native_environment"]["bytes"]:
            raise ValueError("Native environment byte proof failed")
        python = prepare(environment, scratch / "environment", spec["environment_sha256"],
                         {"versions": spec["versions"], "lerobot_source_hashes": {}})
        archive_path = exact_file(inputs, "NATIVE_PACKET.tar.bin", spec["native_packet"]["sha256"])
        if archive_path.stat().st_size != spec["native_packet"]["bytes"] or digest(archive_path) != spec["native_packet"]["sha256"]:
            raise ValueError("Native packet byte proof failed")
        native_dir = work / "native_inputs"
        native_dir.mkdir()
        with tarfile.open(archive_path, "r") as archive:
            root = native_dir.resolve()
            for member in archive.getmembers():
                target = (native_dir / member.name).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("Native archive path escapes staging root")
            archive.extractall(native_dir)
        mujoco_wheel = next(native_dir.rglob("mujoco-*.whl"))
        graphics_wheels = [next(native_dir.rglob("pyopengl-*.whl")), next(native_dir.rglob("glfw-*.whl"))]
        subprocess.run([sys.executable, "-m", "pip", "--python", str(python),
                        "install", "--quiet", "--no-index", "--no-deps", str(mujoco_wheel),
                        *map(str, graphics_wheels)],
                       check=True, timeout=180)
        env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        code = ("import sys,json;from pathlib import Path;sys.path.insert(0,sys.argv[1]);"
                "from a02_native_qualification import run;"
                "raise SystemExit(run(json.loads(Path(sys.argv[2]).read_bytes()),Path(sys.argv[1]),Path(sys.argv[3]),sys.argv[4]) or 0)")
        spec_path = scratch / "SPEC.json"
        write_json(spec_path, spec)
        first = subprocess.run([str(python), "-I", "-B", "-c", code, str(source_root), str(spec_path), str(output), "phase1"],
                               env=env, timeout=1800, capture_output=True, text=True)
        (work / "NATIVE_PHASE1_STDOUT.txt").write_text(first.stdout or "", encoding="utf-8")
        (work / "NATIVE_PHASE1_STDERR.txt").write_text(first.stderr or "", encoding="utf-8")
        write_json(work / "NATIVE_PHASE1_RETURN.json", {"returncode": first.returncode, "automatic_replay": False})
        if first.returncode != 99:
            raise RuntimeError(f"Native STOP phase did not create its expected checkpoint, returncode={first.returncode}")
        second = subprocess.run([str(python), "-I", "-B", "-c", code, str(source_root), str(spec_path), str(output), "phase2"],
                                env=env, timeout=1800, capture_output=True, text=True)
        (work / "NATIVE_PHASE2_STDOUT.txt").write_text(second.stdout or "", encoding="utf-8")
        (work / "NATIVE_PHASE2_STDERR.txt").write_text(second.stderr or "", encoding="utf-8")
        write_json(work / "NATIVE_PHASE2_RETURN.json", {"returncode": second.returncode, "automatic_replay": False})
        second.check_returncode()
    target = work / (spec["run_id"] + ".tar.gz")
    manifest = make_archive(output, target)
    sha = digest(target)
    final = work / f"doastra_{spec['run_id']}_{sha[:16]}.tar.gz"
    target.rename(final)
    write_json(work / "AB_A_NATIVE_QUALIFICATION_ARCHIVE_RECEIPT.json", {
        "status": "NATIVE_QUALIFICATION_COMPUTED_AWAITING_DRIVE", "run_id": spec["run_id"],
        "archive": {"name": final.name, "bytes": final.stat().st_size, "sha256": sha, "files": manifest},
        "automatic_replay": False,
    })
    write_json(work / "AB_A_NATIVE_QUALIFICATION.json", read(output / "AB_A_NATIVE_QUALIFICATION.json"))
