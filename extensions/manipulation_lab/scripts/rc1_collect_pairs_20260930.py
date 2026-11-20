"""RC1 pair collection — home episodes plus controlled +/-10 mm joint-translation episodes.

The lab's research recorder only offers the default (home) and m1_transport profiles, and a
joint translation of the whole task frame (object and goal together) is exactly the RC1 pair
condition.  This collector reuses the lab's own primitives (env, expert, identity, progress,
episode committing) and adds one new, explicitly recorded condition:

* home      — env.reset(seed) with the standard draw;
* shifted   — the same seed's draw translated by delta = +/-0.010 m on exactly one axis
  (object and goal both), i.e. the joint translation the RC1 candidate must be invariant to.

Episodes are committed with the same manifest/episode contract `verify_episode` checks, so
the recorded runs are auditable by the lab's own tools.  Purpose is research; every attempt
is recorded whether or not the expert succeeds, and shortfalls are recorded, not retried.
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "src"))

PY = LAB / ".venv-train/Scripts/python.exe"


def plan(queue):
    """(attempt list, manifest extras) for one queue: 24 home + 8 base resets x 2 axes x 2 signs."""
    home_seeds = list(range(884001 if queue == "A" else 884101, 884025 if queue == "A" else 884125))
    shifted = []
    number = 884026 if queue == "A" else 884126
    for base in home_seeds[:8]:
        for axis in (0, 1):
            for sign in (1, -1):
                shifted.append({"seed": number, "base_seed": base, "axis": axis,
                               "sign": sign, "delta": sign * 0.010})
                number += 1
    attempts = ([{"index": i, "seed": s, "condition": "home"} for i, s in enumerate(home_seeds)]
                + [attempts_shift_index(len(home_seeds) + i, a)
                   for i, a in enumerate(shifted)])
    return attempts, home_seeds, shifted


def attempts_shift_index(index, payload):
    return dict(payload, condition="shifted", index=index)


def collect(args):
    import numpy as np

    from manipulation_lab.runner import (RunLock, append_state, identity, packed,
                                         preflight, progress, should_stop)
    from manipulation_lab.specs import TaskSpec
    from manipulation_lab.storage import (ROOT, atomic_write, digest, file_hash,
                                          inside, write_json)

    attempts, home_seeds, shifted = plan(args.queue)
    run = inside(args.run)
    if run.exists():
        raise SystemExit(f"{run} exists; RC1 collection is write-once")
    run.mkdir(parents=True, exist_ok=False)
    spec = TaskSpec()
    current = identity(spec, True)
    current["purpose"] = "research"
    current["rc1_collection"] = {"schema": "rc1-joint-pair-v1", "delta_m": 0.010,
                                  "axes": [0, 1], "queue": args.queue,
                                  "home_seeds": home_seeds}
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
        for relative in current["files"]:
            out.write(ROOT / relative, relative)
    atomic_write(run / "source.zip", archive.getvalue())
    ownership = preflight(render=True, scope="shared_project", run=run)
    manifest = {"identity": current, "identity_hash": digest(current), "attempts": attempts,
                "max_seconds": args.max_seconds, "seeds": [a["seed"] for a in attempts],
                "source_archive_sha256": file_hash(run / "source.zip"),
                "preflight": ownership}
    write_json(run / "manifest.json", manifest)
    with RunLock(run):
        from manipulation_lab.env import CubeEnv
        from manipulation_lab.runner import save_progress
        from manipulation_lab.expert import ScriptedExpert

        used = 0.0
        session = time.monotonic()
        successes = failures = 0
        progress(run, "collect", "RUNNING", 0, len(attempts), elapsed=0,
                 budget=args.max_seconds)
        for attempt in attempts:
            index = attempt["index"]
            directory = run / "episodes" / f"{index:03d}"
            if directory.exists():
                from manipulation_lab.runner import verify_episode

                existing = verify_episode(directory, manifest)
                successes += int(existing["success"])
                failures += int(not existing["success"])
                continue
            if should_stop(run, scope="shared_project") \
                    or used + time.monotonic() - session >= args.max_seconds:
                break
            progress(run, "collect", "RUNNING", index, len(attempts),
                     elapsed=used + time.monotonic() - session, budget=args.max_seconds,
                     seed=attempt["seed"], condition=attempt["condition"])
            with CubeEnv(spec, render=True) as env:
                expert = ScriptedExpert(spec)
                history = {"action": [], "phase": []}
                draw = np.random.default_rng(attempt["seed"])
                obj = np.asarray([0.24, 0.]) + draw.uniform(-0.008, 0.008, 2)
                goal = np.asarray([0.24, 0.065]) + draw.uniform(-0.008, 0.008, 2)
                if attempt["condition"] == "shifted":
                    shift = np.zeros(2)
                    shift[attempt["axis"]] = attempt["delta"]
                    obj, goal = obj + shift, goal + shift
                episode_start = time.monotonic()
                append_state(history, env, env.reset(attempt["seed"], object_xy=obj,
                                                     goal_xy=goal))
                while not env.tracker.success and env.step_count < spec.max_steps:
                    if should_stop(run, scope="shared_project"):
                        break
                    action = expert.action(env.truth(), env.target)
                    obs, _, _, _, _info = env.step(action)
                    history["action"].append(action.copy())
                    history["phase"].append(expert.phase)
                    append_state(history, env, obs)
                arrays = {k: np.asarray(v) for k, v in history.items()}
                arrays["action"] = arrays["action"].reshape(-1, 4)
                staging = run / "episodes" / f".pending-{index:03d}"
                staging.mkdir(parents=True, exist_ok=False)
                trace = packed(arrays)
                atomic_write(staging / "trace.npz", trace)
                duration = time.monotonic() - episode_start
                success = bool(env.tracker.success)
                receipt = {"index": index, "seed": attempt["seed"],
                           "identity": digest(current), "source": "simulation_expert",
                           "steps": int(env.step_count), "success": success,
                           "lifted": bool(env.tracker.lifted),
                           "termination": "success" if success else "timeout",
                           "error": None, "seconds": duration,
                           "final_phase": expert.phase,
                           "trace_sha256": file_hash(staging / "trace.npz"),
                           "condition": attempt["condition"],
                           "base_seed": attempt.get("base_seed"),
                           "axis": attempt.get("axis"), "sign": attempt.get("sign"),
                           "delta": attempt.get("delta")}
                write_json(staging / "episode.json", receipt)
                from manipulation_lab.runner import verify_episode

                verify_episode(staging, manifest)     # instrumented, not inferred
                os.rename(staging, directory)
                successes += int(success)
                failures += int(not success)
                write_json(run / "elapsed.json",
                           {"seconds": used + time.monotonic() - session}, replace=True)
        write_json(run / "STATUS.json", {"expected": len(attempts), "complete": len(attempts),
                                          "successes": successes, "failures": failures})
        progress(run, "collect", "COMPLETE", len(attempts), len(attempts),
                 elapsed=used + time.monotonic() - session, budget=args.max_seconds,
                 accepted=len(attempts), successes=successes, failures=failures)
    print(f"collected {len(attempts)} attempts in {run} "
          f"(successes {successes}, failures {failures})", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", choices=("A", "B"), required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--max-seconds", type=int, default=3600)
    args = parser.parse_args(argv)
    env = {**os.environ, "PYTHONPATH": str(LAB / "src"), "PYTHONUTF8": "1"}
    result = subprocess.run([str(PY), "-B", "-m", "manipulation_lab", "status"],
                            cwd=str(LAB), env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit("lab status preflight failed")
    return collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
