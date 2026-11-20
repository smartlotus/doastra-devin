"""Measure exact native observation cost on one previously opened reset."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


THREADS = (1, 2, 4)
OBSERVATIONS = 24


def worker(run, stop):
    spec = json.loads((run / "FROZEN.json").read_bytes())
    assert spec["program_sha256"] == sha256(Path(__file__).read_bytes()).hexdigest()
    assert sys.platform == "linux" and sys.version_info[:3] == (3, 13, 15)
    assert os.environ["MUJOCO_GL"] == "egl" and os.environ["LIBGL_ALWAYS_SOFTWARE"] == "1"
    threads = int(os.environ["LP_NUM_THREADS"])
    assert threads in THREADS
    root = run.parent
    native = root / "local_visual_reset_qualification_001"
    plan = json.loads((native / "PREPARED_001.json").read_bytes())
    helper_source = Path(__file__).resolve().parents[2] / "local_visual_reset_qualification"
    worktree = helper_source.parents[3]
    scene = native / "scene/environment"
    sys.path[:0] = [str(native / "site"), str(scene / "src"), str(helper_source), str(worktree / "research")]
    import mujoco
    import numpy as np
    from OpenGL import GL
    from probe_reset import load_native_helper, proof
    from ab_b.native_state import integration
    from ab_b.serving import prepare_history

    assert mujoco.__version__ == "3.3.7" and np.__version__ == "2.2.6"
    assert proof((Path(mujoco.__file__).parent/"libmujoco.so.3.3.7").read_bytes())["sha256"] == plan["library_sha256"]
    for name, pin in plan["scene"].items():
        assert proof((native/"scene"/name).read_bytes()) == pin
    load_native_helper(scene / "src/helper.py")
    from env_gym_ee import PushT

    started = time.monotonic()
    cpu_started = time.process_time()
    env = PushT(scene / "model/human_env.xml", max_steps=1000)
    try:
        assert not stop.exists() and not (run/"STOP").exists()
        first, _ = env.reset(seed=plan["seed"])
        original = plan["expected_reset"]
        env.renderer._gl_context.make_current()
        renderer = {key: GL.glGetString(flag).decode() for key, flag in (
            ("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER), ("version", GL.GL_VERSION))}
        assert "Mesa" in renderer["vendor"] and "llvmpipe" in renderer["renderer"]
        initial, identity = prepare_history(first, first, previous_step=0, current_step=0)
        native_hash = sha256(integration(env, mujoco).tobytes()).hexdigest()
        assert identity == original["observation_sha256"] and native_hash == original["integration_sha256"]
        measured = []
        for _ in range(OBSERVATIONS):
            assert time.monotonic() - started < 75 and not stop.exists() and not (run/"STOP").exists()
            before = time.perf_counter()
            current = env.get_observation()
            elapsed = time.perf_counter() - before
            _, current_hash = prepare_history(initial[-1], current, previous_step=0, current_step=0)
            assert current_hash == identity and sha256(integration(env, mujoco).tobytes()).hexdigest() == native_hash
            assert env.current_step == 0
            measured.append(elapsed)
        value = dict(threads=threads, renderer=renderer, logical_cpu_count=os.cpu_count(),
                     exact_observations=len(measured), reset_calls=1, rendered_frames=2*(OBSERVATIONS+1),
                     control_calls=0, policy_queries=0, updates=0, per_observation_seconds=measured,
                     wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu_started)
        with (run / f"LP_{threads}_RESULT.json").open("x", encoding="utf-8") as file:
            json.dump(value, file, allow_nan=False)
    finally:
        env.close()


def host():
    import seal_roots as preparation

    root = preparation.RUNTIME
    native = preparation.NATIVE
    run = root / "opened_reset_renderer_profile_001"
    assert not (preparation.ROOT/"STOP").exists() and not (root/"STOP").exists()
    run.mkdir()
    scope = dict(status="FROZEN_OPENED_RESET_RENDER_ONLY", original_reset=preparation.proof(native/"RESET_RESULT_001.json"),
                 program_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), configurations=THREADS,
                 max_resets=3, max_rendered_frames=150, paired_observation_calls=72, controls=0,
                 policy_queries=0, optimizer_updates=0, automatic_replay=False)
    preparation.write(run / "FROZEN.json", scope)
    python = preparation.wsl(native / "python")
    combined = Counter()
    summaries = []
    for threads in THREADS:
        command = ["wsl.exe", "-d", "Ubuntu-24.04", "--exec", "env", f"PYTHONHOME={python}",
                   f"LD_LIBRARY_PATH={python}/lib", "MUJOCO_GL=egl", "LIBGL_ALWAYS_SOFTWARE=1", "EGL_PLATFORM=surfaceless",
                   f"LP_NUM_THREADS={threads}", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
                   f"{python}/bin/python3.13", "-I", "-B", preparation.wsl(Path(__file__)), "--worker",
                   preparation.wsl(run), preparation.wsl(root)+"/STOP"]
        subprocess.run(command, check=True, timeout=90)
        row = preparation.read(run / f"LP_{threads}_RESULT.json")
        assert row["threads"] == threads and row["exact_observations"] == len(row["per_observation_seconds"]) == OBSERVATIONS
        for name in ("reset_calls", "rendered_frames", "control_calls", "policy_queries", "updates"):
            combined[name] += row[name]
        times = row["per_observation_seconds"][2:]
        summaries.append(dict(threads=threads, median_seconds=statistics.median(times),
                              maximum_seconds=max(times), result=preparation.proof(run / f"LP_{threads}_RESULT.json")))
    assert combined == dict(reset_calls=3, rendered_frames=150, control_calls=0, policy_queries=0, updates=0)
    result = dict(status="LOCAL_EXACT_RENDER_COMPONENT_MEASURED", measured=summaries, counts=dict(combined),
                  evidence_scope="LOCAL_WSL_STATIC_OPENED_STATE_NOT_COLAB_EPISODE")
    preparation.write(run / "INDEPENDENT_AUDIT.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(*map(Path, sys.argv[2:]))
    else:
        host()
