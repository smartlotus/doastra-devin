"""Replay six fixed controls with exact native parity before reflected prediction."""
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import signal
import sys
import tarfile
import time
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
WORKTREE = HERE.parents[3]
NATIVE = ROOT / ".runtime/ab_b_local_20261110/local_visual_reset_qualification_001"


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    temporary = path.with_suffix(".part")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def unpack(blob, cases):
    import numpy as np

    packets = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r") as tar:
        for case in cases:
            pin = case["snapshot"]
            member = tar.getmember(pin["path"])
            require(member.isfile() and member.size == pin["bytes"] <= 8*1024**2, "snapshot compressed bound differs")
            with tar.extractfile(member) as handle:
                raw = handle.read(member.size + 1)
            require(len(raw) == pin["bytes"] and digest(raw) == pin["sha256"], "snapshot payload changed")
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                names = {"metadata", "mjdata", "integration", "body_pos", "body_quat",
                         "pending", "joints", "cam_top", "cam_side"}
                members = archive.infolist()
                require(len(members) == len(names) and {x.filename for x in members} == {f"{n}.npy" for n in names}
                        and sum(x.file_size for x in members) <= 24*1024**2, "snapshot expanded bound differs")
            with np.load(io.BytesIO(raw), allow_pickle=False) as packet:
                packets[case["id"]] = {key: packet[key] for key in packet.files}
    return packets


def run(run_dir):
    started = time.monotonic()
    frozen = read(run_dir / "CONTRACT.json")
    payload = {key: value for key, value in frozen.items() if key != "contract"}
    assert digest(json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()) == frozen["contract"]
    assert all(digest((WORKTREE/name).read_bytes()) == pin for name,pin in frozen["programs"].items())
    attempt = run_dir / "ATTEMPT.json"
    require(not attempt.exists() and not (run_dir / "RESULT.json").exists(), "preserve previous attempt")
    counts = dict(restores=0, controls=0, physics_steps=0, resets=0, model_queries=0, optimizer_updates=0)
    output = dict(status="INCOMPLETE", contract=frozen["contract"], attempted=counts, trials=[], failure=None)
    env = None

    def timeout(*_):
        raise TimeoutError("local native prefix deadline")

    def guard():
        require(time.monotonic()-started < 120, "local native prefix deadline")
        require(not any(p.exists() for p in (ROOT/"STOP", run_dir.parent/"STOP", run_dir/"STOP")),
                "scoped pause before next control")

    def restore_and_step(case, arm):
        guard()
        label = case["id"] + "_" + arm
        result = dict(case=case["id"], arm=arm, controls=[])
        output["trials"].append(result)
        counts["restores"] += 1
        write(attempt, dict(scope=frozen["contract"], pending=label+"_restore", counts=counts))
        history, pending, meta = restore(env, mj, packets[case["id"]], binding=case["snapshot_binding"])
        require(meta["step"] == case["cut_control"] and not len(pending), "restore clock or queue differs")
        require(meta["input_sha256"] == case["history_sha256"]
                and array_sha(integration(env, mj)) == case["integration_sha256"], "cut identity differs")
        if arm == "OPPOSITE_DELTA":
            original, sibling = (np.asarray(case["blocks"][name], dtype=np.float32)
                                 for name in ("ORIGINAL", "SIBLING_BLOCK"))
            block = (2*original.astype(np.float64)-sibling).astype(np.float32)
            require(array_sha(block) == case["opposite_delta_sha256"], "opposite block hash differs")
            expected = None
        else:
            block = np.asarray(case["blocks"][arm], dtype=np.float32)
            expected = case["expected"][arm]
        lo, hi = map(np.asarray, frozen["action_bounds_m"])
        require(block.shape == (6, 2) and np.all((block >= lo) & (block <= hi)), "fixed block escaped envelope")
        for index, action in enumerate(block):
            guard()
            require(counts["controls"] < 54, "fixed prefix control bound exhausted")
            counts["controls"] += 1
            counts["physics_steps"] += 50
            write(attempt, dict(scope=frozen["contract"], pending=label+f"_control_{index+1}", counts=counts))
            frame, _, success, truncated, info = env.step(action)
            step = env.current_step
            require(step == case["cut_control"]+index+1 and not truncated, "native prefix clock differs")
            require(np.array_equal(action, env.data.mocap_pos[env.mocap_id,:2].astype(np.float32)),
                    "applied XY action differs")
            history, obs = prepare_history(history[-1], frame, previous_step=step-1,current_step=step)
            row = dict(step=step, action=action.tolist(), success=bool(success), truncated=bool(truncated),
                       dxy_m=float(info["dxy"]), yaw_deg=float(info["dyaw"]), observation_sha256=obs,
                       integration_sha256=array_sha(integration(env, mj)))
            result["controls"].append(row)
            require(math.isfinite(row["dxy_m"]) and math.isfinite(row["yaw_deg"])
                    and row["success"] == (row["dxy_m"] <= .015 and abs(row["yaw_deg"]) <= 5),
                    "nonfinite metric or terminal predicate differs")
            if expected is not None:
                prior = expected[index]
                exact = all(row[key] == prior[key] for key in row if key not in ("dxy_m","yaw_deg"))
                result["last_comparison"] = dict(exact=exact, expected=prior, observed=row)
                require(exact and abs(row["dxy_m"]-prior["dxy_m"]) <= 1e-12
                        and abs(row["yaw_deg"]-prior["yaw_deg"]) <= 1e-10, "archived control parity mismatch")
            if success:
                break
        require(expected is None or len(result["controls"]) == 6, "archived prefix ended early")
        result["complete"] = True
        write(attempt, dict(scope=frozen["contract"], pending=None, counts=counts))

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(120)
    try:
        guard()
        size = frozen["snapshot_archive"]["bytes"]
        blob = sys.stdin.buffer.read(size+1)
        require(len(blob) == size and digest(blob) == frozen["snapshot_archive"]["sha256"], "snapshot archive changed")
        require(sys.platform == "linux" and sys.version_info[:3] == (3,13,15)
                and Path(sys.executable).resolve().is_relative_to((NATIVE/"python").resolve())
                and os.environ.get("MUJOCO_GL") == "egl" and os.environ.get("LIBGL_ALWAYS_SOFTWARE") == "1",
                "qualified local CPU runtime required")
        sys.path[:0] = [str(NATIVE/"site"),str(NATIVE/"scene/environment/src"),str(WORKTREE),
                       str(HERE.parent/"local_visual_reset_qualification")]
        import mujoco as mj
        import numpy as np
        from probe_reset import load_native_helper
        load_native_helper(NATIVE/"scene/environment/src/helper.py")
        from env_gym_ee import PushT
        from research.ab_b.native_state import integration,restore
        from research.ab_b.serving import prepare_history

        def array_sha(value):
            return digest(np.ascontiguousarray(value).tobytes())
        require(mj.__version__ == "3.3.7" and np.__version__ == "2.2.6"
                and digest((Path(mj.__file__).parent/"libmujoco.so.3.3.7").read_bytes()) == frozen["library_sha256"],
                "native library differs")
        for relative, pin in frozen["scene"].items():
            raw = (NATIVE/"scene"/relative).read_bytes()
            require(len(raw) == pin["bytes"] and digest(raw) == pin["sha256"], "scene bytes changed")
        packets = unpack(blob, frozen["cases"])
        guard()
        write(attempt, dict(scope=frozen["contract"], pending=None, counts=counts))
        env = PushT(NATIVE/"scene/environment/model/human_env.xml", max_steps=1000)
        require(env.model.opt.timestep == .002, "native integration clock differs")
        env.renderer._gl_context.make_current()
        from OpenGL import GL
        output["renderer"] = {name: GL.glGetString(flag).decode() for name, flag in
                              (("vendor",GL.GL_VENDOR),("renderer",GL.GL_RENDERER),("version",GL.GL_VERSION))}
        require(output["renderer"] == frozen["renderer"], "qualified CPU renderer differs")
        for case in frozen["cases"]:
            for arm in ("ORIGINAL","SIBLING_BLOCK"):
                restore_and_step(case, arm)
        require(counts["restores"] == 6 and counts["controls"] == 36, "archived parity dose differs")
        for case in frozen["cases"]:
            restore_and_step(case, "OPPOSITE_DELTA")
        require(counts["restores"] == 9 and "torch" not in sys.modules, "reflected prefix scope differs")
        output["status"] = "CPU_PREFIX_PARITY_AND_REFLECTION_COMPLETE"
    except Exception as error:
        output["failure"] = dict(type=type(error).__name__, message=str(error)[:220])
    finally:
        signal.alarm(0)
        if env is not None:
            env.close()
        output["active_seconds"] = time.monotonic() - started
        write(run_dir/"RESULT.json", output)
    print(json.dumps({key:output[key] for key in ("status","attempted","failure","active_seconds")}))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
