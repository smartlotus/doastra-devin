"""One local coordinator, one compute child, any number of read-only monitors."""
import os
from dataclasses import asdict
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from .runtime import Blocked, archive_dead_worker_lock, owner_alive
from .storage import ROOT, atomic_write, canonical, digest, file_hash, inside, read_json, write_json
from .telemetry import read_progress

STAGES = ("collect", "prepare", "train", "baseline", "evaluate", "compare", "spatial")
CORE = STAGES[:6]
CONTROL = ROOT / ".runtime/control"
ACTIVE = CONTROL / "active.lock"


def load_plan(path):
    path = inside(path)
    c = read_json(path)
    required = {"name", "purpose", "collection_config", "training_config", "dataset", "training_run", "evaluation", "comparison"}
    if not required.issubset(c) or set(c) - required - {"c3_coverage_gate"}:
        raise ValueError("Operator plan keys do not match schema")
    collection = read_json(inside(c["collection_config"]))
    training = read_json(inside(c["training_config"]))
    if not {"run", "task", "seeds", "max_seconds"}.issubset(collection) or set(collection) - {"run", "task", "seeds", "max_seconds", "reset_profile"}:
        raise ValueError("Collection config keys")
    if c["purpose"] not in ("research", "development_only") or training["purpose"] != c["purpose"]:
        raise ValueError("Plan/training purpose mismatch")
    from .learning import TrainSpec
    training = asdict(TrainSpec(**training))
    if "c3_coverage_gate" in c:
        gate = c["c3_coverage_gate"]
        if (c["purpose"] != "development_only" or collection.get("reset_profile") != "c3_x_offset_v1"
                or training["resource_scope"] != "manipulation_lab"
                or set(gate) != {"min_accepted_episodes", "min_train_dx_moving_fraction", "min_positive_dx_frames", "min_negative_dx_frames"}
                or type(gate["min_accepted_episodes"]) is not int or not 6 <= gate["min_accepted_episodes"] <= 20
                or type(gate["min_train_dx_moving_fraction"]) not in (int, float)
                or not 0 < gate["min_train_dx_moving_fraction"] <= 1
                or any(type(gate[key]) is not int or gate[key] < 1 for key in ("min_positive_dx_frames", "min_negative_dx_frames"))):
            raise ValueError("Invalid C3 coverage gate")
    if collection["task"] not in ("cube_place", "cube_lift"):
        raise ValueError("Unsupported operator task")
    if not collection["seeds"] or len(set(collection["seeds"])) != len(collection["seeds"]):
        raise ValueError("Invalid collection seed schedule")
    evaluation = c["evaluation"]
    if set(evaluation) != {"seeds", "baseline_run", "run", "spatial_run", "max_seconds", "spatial_max_seconds"}:
        raise ValueError("Evaluation config keys")
    if not evaluation["seeds"] or len(set(evaluation["seeds"])) != len(evaluation["seeds"]) or set(evaluation["seeds"]) & set(collection["seeds"]):
        raise ValueError("Evaluation seeds overlap demonstrations or repeat")
    for seeds in (collection["seeds"], evaluation["seeds"]):
        if any(type(s) is not int or s < 0 for s in seeds):
            raise ValueError("Invalid seed")
    seed_cap = 1000 if c["purpose"] == "research" else 20
    seconds_cap = 86400 if c["purpose"] == "research" else 600
    if len(collection["seeds"]) > seed_cap or len(evaluation["seeds"]) > seed_cap:
        raise ValueError("Seed budget exceeds profile")
    for seconds in (collection["max_seconds"], evaluation["max_seconds"], evaluation["spatial_max_seconds"]):
        if type(seconds) is not int or not 1 <= seconds <= seconds_cap:
            raise ValueError("Invalid operator time budget")
    targets = [collection["run"], c["dataset"], c["training_run"], evaluation["baseline_run"], evaluation["run"], evaluation["spatial_run"], c["comparison"]]
    paths = [inside(p) for p in targets]
    if ROOT / "datasets" not in paths[1].parents or ROOT / "reports" not in paths[-1].parents:
        raise ValueError("Dataset/report output outside designated module roots")
    if len(set(paths)) != len(paths) or any(a in b.parents for i, a in enumerate(paths) for j, b in enumerate(paths) if i != j):
        raise ValueError("Operator output paths overlap")
    purpose = c["purpose"]
    run_roots = ["runs/expert", "runs/training", "runs/evaluation"] if purpose == "research" else [".runtime/rehearsals", ".runtime/training", ".runtime/evaluation"]
    for p, root in [(paths[0], run_roots[0]), (paths[2], run_roots[1]), *[(p, run_roots[2]) for p in paths[3:6]]]:
        if ROOT / root not in p.parents:
            raise ValueError("Operator run outside profile root")
    return {**c, "collection": collection, "training": training, "plan_path": str(path)}


def targets(plan):
    e = plan["evaluation"]
    return {"collect": inside(plan["collection"]["run"]), "prepare": inside(plan["dataset"]),
            "train": inside(plan["training_run"]), "baseline": inside(e["baseline_run"]),
            "evaluate": inside(e["run"]), "spatial": inside(e["spatial_run"]), "compare": inside(plan["comparison"])}


def check_c3_coverage(plan):
    """Freeze a train-only movement check before admitting C3 training."""
    import numpy as np
    from .dataset import verify_dataset
    gate = plan.get("c3_coverage_gate")
    if gate is None:
        return None
    dataset = targets(plan)["prepare"]
    bundle = verify_dataset(dataset, partitions=("train", "validation"))
    rows = {row["id"]: row for row in bundle["episodes"]}
    count = positive = negative = frames = 0
    for episode_id in bundle["splits"]["train"]:
        row = rows[episode_id]
        actions = np.load(dataset / row["files"]["action"]["path"], mmap_mode="r", allow_pickle=False)
        dx = actions[:, 0]
        positive += int((dx > .2).sum())
        negative += int((dx < -.2).sum())
        frames += len(dx)
    count = positive + negative
    result = {"schema_version": "c3-coverage-gate-v1", "dataset_bundle_sha256": file_hash(dataset / "bundle.json"),
              "frozen_gate": gate, "accepted_episodes": len(bundle["episodes"]),
              "train_episodes": len(bundle["splits"]["train"]), "train_frames": frames,
              "train_dx_moving_frames": count, "train_dx_moving_fraction": count / frames,
              "positive_dx_frames": positive, "negative_dx_frames": negative,
              "test_arrays_opened": False}
    result["status"] = "PASS" if (
        result["accepted_episodes"] >= gate["min_accepted_episodes"]
        and count / frames >= gate["min_train_dx_moving_fraction"]
        and positive >= gate["min_positive_dx_frames"]
        and negative >= gate["min_negative_dx_frames"]) else "FAIL"
    receipt = dataset / "C3_COVERAGE_GATE.json"
    if receipt.exists():
        if read_json(receipt) != result:
            raise Blocked("C3 coverage receipt differs from current dataset/plan")
    else:
        write_json(receipt, result)
    if result["status"] != "PASS":
        raise Blocked(f"C3 train data coverage gate failed; see {receipt}")
    return result


def fingerprint():
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in [*sorted((ROOT / "src").rglob("*.py")),
                                                                *sorted((ROOT / "scripts").glob("*.ps1"))]}


def verify_request(operation):
    operation = inside(operation)
    request = read_json(operation / "request.json")
    if request.get('kind') in ('cubeplace_horizon', 'cubeplace_placement', 'cubeplace_ablation', 'cubeplace_provenance',
                               'cubeplace_residual'):
        from .horizon_runtime import verify_request as verify_horizon_request
        return verify_horizon_request(operation)
    if request.get('kind') == 'cubeplace_memory':
        from .cubeplace_operation import verify_request as verify_cubeplace_request
        return verify_cubeplace_request(operation)
    if digest(request["plan"]) != request["plan_hash"] or request["source"] != fingerprint():
        raise Blocked("Frozen operator plan/code identity changed; do not rewrite the old request")
    for name in ("collect.json", "train.json"):
        if file_hash(operation / name) != request["input_hashes"][name]:
            raise Blocked("Frozen operator input changed")
    return request


def command_for(operation, plan, stage):
    t = targets(plan)
    run = t[stage]
    manifest = (run / "manifest.json").exists()
    if stage == "collect":
        if manifest:
            return ["resume", "--run", str(run)]
        if plan["purpose"] == "research":
            return ["collect", "--config", str(operation / "collect.json"), "--execute"]
        seeds = plan["collection"]["seeds"]
        if seeds != list(range(seeds[0], seeds[0] + len(seeds))):
            raise ValueError("Development rehearsal operator requires contiguous seeds")
        return ["rehearse", "--run", str(run), "--task", plan["collection"]["task"], "--count", str(len(seeds)),
                "--seed", str(seeds[0]), "--render", "--max-seconds", str(plan["collection"]["max_seconds"]),
                "--resource-scope", plan["training"]["resource_scope"],
                "--reset-profile", plan["collection"].get("reset_profile", "default")]
    if stage == "prepare":
        return ["prepare-data", "--runs", str(t["collect"]), "--out", str(run),
                "--resource-scope", plan["training"]["resource_scope"],
                *(["--resume"] if run.exists() else [])]
    if stage == "train":
        return ["train-resume", "--run", str(run), "--execute"] if manifest else [
            "train", "--run", str(run), "--dataset", str(t["prepare"]), "--config", str(operation / "train.json"), "--execute"]
    if stage in ("baseline", "evaluate", "spatial"):
        if manifest:
            return ["evaluate-resume", "--run", str(run), "--execute"]
        step = 0 if stage == "baseline" else plan["training"]["updates"]
        checkpoint = t["train"] / "checkpoints" / f"step_{step:06d}"
        return ["evaluate", "--run", str(run), "--checkpoint", str(checkpoint), "--seeds",
                *map(str, plan["evaluation"]["seeds"]), "--purpose", plan["purpose"], "--execute",
                "--max-seconds", str(plan["evaluation"]["spatial_max_seconds" if stage == "spatial" else "max_seconds"]),
                *(["--spatial"] if stage == "spatial" else [])]
    return ["compare", "--before", str(t["baseline"]), "--after", str(t["evaluate"]), "--out", str(t["compare"])]


def prerequisite(plan, stage):
    t = targets(plan)
    required = {"prepare": t["collect"] / "STATUS.json", "train": t["prepare"] / "bundle.json",
                "baseline": t["train"] / "TRAINING_REPORT.json", "evaluate": t["train"] / "TRAINING_REPORT.json",
                "spatial": t["train"] / "TRAINING_REPORT.json", "compare": t["evaluate"] / "EVALUATION_REPORT.json"}
    if stage in required and not required[stage].is_file():
        raise Blocked(f"Missing prerequisite: {required[stage]}")
    if stage == "train":
        check_c3_coverage(plan)


def completed(plan, stage):
    t = targets(plan)[stage]
    if stage == "collect":
        from .runner import report
        m = read_json(t / "manifest.json")
        if m["seeds"] != plan["collection"]["seeds"] or m["max_seconds"] != plan["collection"]["max_seconds"] or m["identity"]["spec"]["task"] != plan["collection"]["task"] or m["identity"]["purpose"] != plan["purpose"]:
            raise Blocked("Existing collection differs from selected plan")
        if (m["identity"].get("resource_scope", "shared_project") != plan["training"]["resource_scope"]
                or m["identity"].get("reset_profile", "default") != plan["collection"].get("reset_profile", "default")):
            raise Blocked("Existing collection scope/reset profile differs from selected plan")
        r = report(t)
        return r["complete"] == r["expected"] and r["technical_failures"] == 0
    if stage == "prepare":
        from .dataset import verify_dataset
        b = verify_dataset(t)
        if {r["source_run"] for r in b["episodes"]} != {str(targets(plan)["collect"])}:
            raise Blocked("Existing dataset uses another collection")
        return True
    if stage == "train":
        m = read_json(t / "manifest.json")
        if m["identity"]["training"] != plan["training"] or m["identity"]["dataset"] != str(targets(plan)["prepare"]) or m["identity"]["dataset_sha256"] != file_hash(targets(plan)["prepare"] / "bundle.json"):
            raise Blocked("Existing training differs from selected plan")
        r = read_json(t / "TRAINING_REPORT.json")
        if not r["complete"] or r["steps"] != plan["training"]["updates"]:
            return False
        if plan.get("c3_coverage_gate") is not None and (
                r.get("status") != "COMPLETE" or r.get("budget_status") != "COMPLETE"
                or r.get("budget_compliant") is not True or r.get("overrun_seconds") != 0):
            return False
        checkpoint = inside(r["checkpoint"])
        receipt = read_json(checkpoint / "checkpoint.json")
        return file_hash(checkpoint / "state.pt") == receipt["sha256"]
    if stage in ("baseline", "evaluate", "spatial"):
        from .evaluation import eval_report
        m = read_json(t / "manifest.json")
        step = 0 if stage == "baseline" else plan["training"]["updates"]
        expected = targets(plan)["train"] / "checkpoints" / f"step_{step:06d}"
        if m["identity"]["checkpoint_path"] != str(expected) or list(dict.fromkeys(m["seeds"])) != plan["evaluation"]["seeds"] or len(m["identity"]["conditions"]) != (5 if stage == "spatial" else 1):
            raise Blocked("Existing evaluation differs from selected plan")
        return eval_report(t)["complete"]
    from .evaluation import compare
    return read_json(t) == compare(targets(plan)["baseline"], targets(plan)["evaluate"])


def _spawn(operation, *, python=None, env=None, command=None):
    log = open(operation / "coordinator.log", "ab", buffering=0)
    try:
        command = command or [str(python or ROOT / ".venv/Scripts/python.exe"), "-B", "-m", "manipulation_lab", "operator-worker", "--operation", str(operation)]
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        import psutil
        write_json(operation / "process.json", {"pid": process.pid, "created": psutil.Process(process.pid).create_time()}, replace=True)
    finally:
        log.close()
    return {"operation": str(operation), "pid": process.pid, "status": "DISPATCHED"}


def select_operation(operation, plan_path):
    row = {"operation": str(inside(operation)), "plan_path": str(inside(plan_path))}
    write_json(CONTROL / "selected.json", row, replace=True)
    write_json(CONTROL / "selections" / (digest(row["plan_path"]) + ".json"), row, replace=True)


def launch(plan_path, stages):
    import psutil
    plan = load_plan(plan_path)
    stages = list(stages)
    if not stages or any(s not in STAGES for s in stages) or len(set(stages)) != len(stages):
        raise ValueError("Invalid stage selection")
    if plan.get("c3_coverage_gate") is not None and "spatial" in stages:
        raise Blocked("C3 development pilot has no spatial authorization")
    if ACTIVE.exists() or (ROOT / ".runtime/worker.lock").exists():
        raise Blocked("A control/worker lock exists; inspect or explicitly resume its operation")
    prerequisite(plan, stages[0])
    reused = []
    for stage in stages:
        if targets(plan)[stage].exists():
            if not completed(plan, stage):
                raise Blocked(f"Output is incomplete: {targets(plan)[stage]}; resume its exact operation")
            reused.append(stage)
    operation = CONTROL / "operations" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    operation.mkdir(parents=True)
    write_json(operation / "collect.json", plan["collection"])
    write_json(operation / "train.json", plan["training"])
    request = {"plan": plan, "plan_hash": digest(plan), "stages": stages, "reused_complete_stages": reused, "source": fingerprint(),
               "requested_at": time.time(), "requested_by": "explicit_operator_action",
               "input_hashes": {n: file_hash(operation / n) for n in ("collect.json", "train.json")}}
    write_json(operation / "request.json", request)
    token = {"operation": str(operation), "pid": os.getpid(), "created": psutil.Process().create_time(), "role": "dispatch"}
    write_json(ACTIVE, token)
    try:
        result = _spawn(operation)
        select_operation(operation, plan_path)
        return result
    except Exception:
        if ACTIVE.exists() and read_json(ACTIVE) == token:
            ACTIVE.unlink()
        raise


def pause(operation):
    operation = inside(operation)
    verify_request(operation)
    marker = operation / "STOP"
    if not marker.exists():
        write_json(marker, {"requested_at": time.time(), "reason": "operator_pause"})
    return {"operation": str(operation), "pause_requested": True, "meaning": "cooperative checkpoint boundary; no process is killed"}


def resume(operation):
    operation = inside(operation)
    request = verify_request(operation)
    if request.get('kind') in ('cubeplace_horizon', 'cubeplace_placement', 'cubeplace_ablation', 'cubeplace_provenance',
                               'cubeplace_residual'):
        from .horizon_runtime import resume as horizon_resume
        return horizon_resume(operation)
    if request.get('kind') == 'cubeplace_memory':
        from .cubeplace_operation import resume as cubeplace_resume
        return cubeplace_resume(operation)
    for name in ("process.json",):
        if (operation / name).exists() and owner_alive(read_json(operation / name)):
            raise Blocked("Coordinator still alive; wait for the pause boundary")
    state = read_json(operation / "state.json") if (operation / "state.json").exists() else {}
    if state.get("child") and owner_alive(state["child"]):
        raise Blocked("Child worker still alive; do not start a second writer")
    claim = operation / "coordinator.claim"
    if claim.exists():
        if owner_alive(read_json(claim)):
            raise Blocked("Coordinator claim is still live")
        claim.rename(operation / f"dead_claim_{time.time_ns()}.json")
    if state.get("status") == "COMPLETE":
        return {"operation": str(operation), "status": "COMPLETE", "spawned": False}
    if ACTIVE.exists():
        token = read_json(ACTIVE)
        if token.get("operation") != str(operation) or owner_alive(token):
            raise Blocked("Active lock belongs to another/live coordinator")
        dest = operation / f"dead_coordinator_{time.time_ns()}.json"
        if read_json(ACTIVE) != token:
            raise Blocked("Coordinator lock changed")
        ACTIVE.rename(dest)
    stage = state.get("stage", request["stages"][0])
    run = targets(request["plan"])[stage]
    archive_dead_worker_lock(run)
    # A .pending directory never became a commit. Preserve it; do not treat it as valid.
    for subdir in ("checkpoints", "episodes"):
        parent = run / subdir
        if parent.exists():
            for pending in parent.glob(".pending*"):
                pending = inside(pending)
                archive = operation / "interrupted_commits" / f"{time.time_ns()}_{pending.name}"
                archive.parent.mkdir(parents=True, exist_ok=True)
                pending.rename(archive)
    import psutil
    token = {"operation": str(operation), "pid": os.getpid(), "created": psutil.Process().create_time(), "role": "dispatch"}
    write_json(ACTIVE, token)
    if (operation / "STOP").exists():
        (operation / "STOP").unlink()
    try:
        result = _spawn(operation)
        select_operation(operation, request["plan"]["plan_path"])
        return result
    except Exception:
        if ACTIVE.exists() and read_json(ACTIVE) == token:
            ACTIVE.unlink()
        raise


def worker(operation):
    import psutil
    operation = inside(operation)
    request = verify_request(operation)
    if request.get('kind') in ('cubeplace_horizon', 'cubeplace_placement', 'cubeplace_ablation', 'cubeplace_provenance',
                               'cubeplace_residual'):
        from .horizon_runtime import worker as horizon_worker
        return horizon_worker(operation)
    if request.get('kind') == 'cubeplace_memory':
        from .cubeplace_operation import worker as cubeplace_worker
        return cubeplace_worker(operation)
    if not ACTIVE.exists() or read_json(ACTIVE).get("operation") != str(operation):
        raise Blocked("Coordinator has no matching dispatch lock")
    token = {"operation": str(operation), "pid": os.getpid(), "created": psutil.Process().create_time(), "role": "coordinator"}
    claim = operation / "coordinator.claim"
    write_json(claim, token)  # Exclusive claim also rejects a second worker for the same operation.
    write_json(ACTIVE, token, replace=True)
    path = operation / "state.json"
    previous = read_json(path) if path.exists() else {}
    done = previous.get("completed_stages", list(request.get("reused_complete_stages", [])))
    state = {"status": "STARTING", "completed_stages": done, "child": None, "updated_at": time.time(),
             "stage_seconds": previous.get("stage_seconds", {})}
    write_json(path, state, replace=True)
    child = None
    try:
        for stage in request["stages"]:
            verify_request(operation)
            state["stage"] = stage
            if stage in done:
                if not completed(request["plan"], stage):
                    raise Blocked("Previously completed stage no longer verifies")
                continue
            if (operation / "STOP").exists():
                state["status"] = "PAUSED"
                break
            prerequisite(request["plan"], stage)
            if stage == "compare" and targets(request["plan"])[stage].exists() and completed(request["plan"], stage):
                done.append(stage)
                continue
            args = command_for(operation, request["plan"], stage)
            shell = shutil.which("pwsh") or shutil.which("powershell")
            if shell is None:
                raise Blocked("PowerShell is required for the module run.ps1 entry")
            command_file = operation / f"command_{stage}.json"
            write_json(command_file, {"command": args}, replace=True)
            command = [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "scripts/worker.ps1"), "-Request", str(command_file)]
            env = dict(os.environ, MANIPULATION_LAB_STOP=str(operation / "STOP"))
            logfile = operation / f"{stage}.log"
            start = time.monotonic()
            accumulated = state["stage_seconds"].get(stage, 0.)
            with open(logfile, "ab", buffering=0) as log:
                flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
                state.update(status="RUNNING", child={"pid": child.pid, "created": psutil.Process(child.pid).create_time()},
                             command=command, log=str(logfile))
                while child.poll() is None:
                    state["updated_at"] = time.time()
                    state["stage_seconds"][stage] = accumulated + time.monotonic() - start
                    write_json(path, state, replace=True)
                    time.sleep(.5)
                state["stage_seconds"][stage] = accumulated + time.monotonic() - start
                state["exit_code"] = child.returncode
                state["child"] = None
                child = None
            if state["exit_code"] != 0:
                status = read_progress(targets(request["plan"])[stage]) if stage != "compare" else None
                state["status"] = "PAUSED" if (operation / "STOP").exists() or (status and status["status"] == "PAUSED") else "FAILED"
                state["error"] = f"Stage {stage} exited {state['exit_code']}; see {logfile}"
                break
            if not completed(request["plan"], stage):
                raise Blocked(f"Stage {stage} exited without verified completion")
            done.append(stage)
            state["completed_stages"] = done
            state["updated_at"] = time.time()
            write_json(path, state, replace=True)
        else:
            state["status"] = "COMPLETE"
    except Exception as exc:
        state.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
    finally:
        state["updated_at"] = time.time()
        write_json(path, state, replace=True)
        # If an unexpected coordinator error leaves a live child, retain the lock.
        if child is None and ACTIVE.exists() and read_json(ACTIVE) == token:
            ACTIVE.unlink()
        if child is None and claim.exists() and read_json(claim) == token:
            claim.unlink()
    return state


def selected_operation(plan_path):
    pointer = CONTROL / "selections" / (digest(str(inside(plan_path))) + ".json")
    if not pointer.exists():
        pointer = CONTROL / "selected.json"
    if pointer.exists():
        row = read_json(pointer)
        if row["plan_path"] == str(inside(plan_path)):
            return inside(row["operation"])
    return None
