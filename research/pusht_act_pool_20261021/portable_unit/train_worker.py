"""Foreground PushT training and two-process GPU recovery qualification."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import uuid
from .manifest import atomic, digest, inside, positive, read, relative, sha, verify
from .checkpoint_store import commit, validate, capacity_check
from .environment import budget_check, qualify_environment
from .dataset_adapter import Dataset, Sampler, check_stats, validate_selection
from .recipe import validate_model_recipe
from . import state


def deployment_identity(m):
    return digest({k: m[k] for k in ("line_id", "data", "stats", "episodes", "assets", "runtime", "experiment")})


def construct(root, m, seed, dose):
    from . import vendor_act as act
    model = act.make_model(seed, inside(root, m["runtime"]["act_config"]),
                           inside(root, m["runtime"]["backbone"]))
    opt, sched = act.optimizer_and_scheduler(model, updates=5000)
    ids = m["data"]["small_episode_ids" if dose == 24 else "large_episode_ids"]
    ds = Dataset(root, m, ids)
    return model, opt, sched, ds, Sampler(ds.rows, seed)


def load_capsule(receipt, identity, platform):
    import torch
    r, obj = validate(receipt, identity)
    if r["platform"] != platform:
        raise ValueError("Runtime differs from saved generation")
    data = torch.load(obj, map_location="cpu", weights_only=False)
    if data["step"] != r["step"] or data["identity"] != identity:
        raise ValueError("Capsule/receipt mismatch")
    return data


def run(root, run_dir, mode, model_id, checkpoint=None, qualification=None):
    if mode in ("train", "qualify-start") and checkpoint is not None:
        raise ValueError("Fresh run cannot import a recovery checkpoint")
    if checkpoint is not None and Path(checkpoint).resolve().parent != Path(run_dir).resolve()/"checkpoints":
        raise ValueError("Recovery receipt must belong to the explicit run")
    import torch
    from . import vendor_act as act
    root, run_dir = Path(root).resolve(), Path(run_dir).resolve()
    m = verify(root)
    # Validate the files actually imported, rather than a second unused copy in the bundle.
    content_hashes = {a["relative_path"]: a["sha256"] for a in m["assets"]}
    for source in Path(__file__).parent.glob("*.py"):
        if content_hashes.get("portable_unit/"+source.name) != sha(source):
            raise ValueError("Executing worker differs from frozen bundle: "+source.name)
    validate_selection(m, root)
    check_stats(root, m)
    platform = qualify_environment(root, m)
    did = deployment_identity(m)
    is_qualification = mode.startswith("qualify")
    if is_qualification:
        item = dict(id="qualification", dose=24, seed=m["experiment"]["optimization_seeds"][0])
        max_seconds = positive(m["budget"]["qualification_max_seconds_per_attempt"], "qualification_max_seconds_per_attempt")
    else:
        if m["status"] != "BUDGET_FROZEN":
            raise ValueError("Formal training requires BUDGET_FROZEN")
        counts = validate_model_recipe(m["experiment"])
        budget_check(m["budget"], counts["model_count"], m["experiment"]["updates_per_model"])
        item = next((v for v in m["experiment"]["model_order"] if v["id"] == model_id), None)
        if item is None:
            raise ValueError("Unregistered model id")
        if qualification is None:
            raise ValueError("Explicit successful qualification receipt required")
        q = read(qualification)
        if q.get("status") != "PASS" or q["deployment_identity"] != did or q["platform"] != platform:
            raise ValueError("Actual platform recovery qualification missing or changed")
        max_seconds = positive(m["budget"]["max_wall_seconds_per_model"], "max_wall_seconds_per_model")
    identity = digest(dict(deployment=did, model=item, run_name=run_dir.name))
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(identity=identity, manifest_sha256=sha(root/"manifest.json"), item=item, mode_family="qualification" if is_qualification else "formal")
    manifest_path = run_dir/"RUN.json"
    fresh = mode in ("train", "qualify-start")
    if fresh:
        if manifest_path.exists() or any(run_dir.iterdir()):
            raise FileExistsError("Fresh run requires an empty explicit directory")
        atomic(manifest_path, meta)
    elif read(manifest_path) != meta:
        raise ValueError("Explicit run manifest identity differs")
    if not fresh:
        previous_status = read(run_dir/"STATUS.json").get("event")
        expected_status = "QUALIFICATION_STAGE1_SAVED" if mode == "qualify-resume" else "PAUSED"
        if previous_status != expected_status:
            raise ValueError("Resume requires exact clean "+expected_status+"; preserve failed/interrupted attempts")
    if (run_dir/"TERMINAL.json").exists():
        raise ValueError("Closed run; do not replay")
    lock = run_dir/"OWNER.json"
    # Drive exclusive creation is a useful single-notebook guard, not a distributed database.
    owner = dict(pid=os.getpid(), host=os.environ.get("HOSTNAME"), attempt=uuid.uuid4().hex,
                 started_utc=time.time(), identity=identity)
    atomic(lock, owner)
    attempt = run_dir/"attempts"/owner["attempt"]
    attempt.mkdir(parents=True)
    anchor = time.monotonic()
    events = attempt/"EVENTS.jsonl"
    def emit(event, **kw):
        row = dict(event=event, **kw, attempt=owner["attempt"], utc=time.time())
        with events.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, allow_nan=False)+"\n"); f.flush()
        print(json.dumps(row), flush=True)
        atomic(run_dir/"STATUS.json", row, replace=True)
    prior_elapsed = 0.
    last_receipt = None
    model = opt = sched = ds = sampler = None
    step = 0
    pause_requested = False
    def request_pause(signum, frame):
        nonlocal pause_requested
        pause_requested = True
    old_handler = signal.signal(signal.SIGINT, request_pause)
    try:
        emit("STARTED", step=0, pid=os.getpid(), platform=platform)
        model, opt, sched, ds, sampler = construct(root, m, item["seed"], item["dose"])
        initial = act.tensor_digest(model.state_dict())
        if checkpoint:
            data = load_capsule(Path(checkpoint), identity, platform)
            step = state.restore(data, model, opt, sched, sampler, identity, platform)
            prior_elapsed = data["elapsed"]
            if mode == "qualify-resume":
                prior_elapsed = max(prior_elapsed, read(run_dir/"QUALIFICATION_STAGE1.json")["elapsed"])
            last_receipt = str(checkpoint)
            del data
        elif not fresh:
            raise ValueError("Resume requires an explicit COMMITTED receipt")
        if mode == "resume":
            (run_dir/"STOP").unlink(missing_ok=True)
        def elapsed():
            return prior_elapsed + time.monotonic()-anchor
        def guard():
            if elapsed() >= max_seconds:
                raise TimeoutError("Frozen cumulative wall budget")
        def save_now(tag):
            nonlocal last_receipt
            local = Path(os.environ.get("DOASTRA_LOCAL_CHECKPOINTS", str(root/"local_checkpoints")))/owner["attempt"]/(tag+".pt")
            reserve=capacity_check(local.parent,run_dir,m["budget"])
            value = state.payload(step, model, opt, sched, sampler, identity, elapsed(), platform)
            state.save(local, value)
            if local.stat().st_size>reserve["reserve_bytes"]:
                raise RuntimeError("Complete capsule exceeds frozen checkpoint reserve; keep local file and earlier commits")
            p = commit(local, run_dir/"checkpoints", dict(step=step, identity=identity, platform=platform,
                         elapsed=elapsed(), initial_tensor_identity=initial), last_receipt)
            last_receipt = str(p)
            # New cloud work retains every completed generation. Old immutable
            # bundles keep their historical, separately frozen retention rules.
            local.unlink()  # Exact attempt temporary, only after verified copy.
            atomic(attempt/(tag+"_RECEIPT.json"), dict(path=str(p)))
            emit("CHECKPOINT_COMMITTED", step=step, receipt=str(p), elapsed=elapsed(),
                 retention="ALL_COMMITTED_GENERATIONS",durability="DESTINATION_FILESYSTEM_READBACK")
            return p
        if mode == "qualify-start":
            if step != 0:
                raise ValueError("Fresh qualification required")
            first = act.update(model, opt, sched, ds, sampler, guard=guard); step = 1
            saved = save_now("split_step1")
            second = act.update(model, opt, sched, ds, sampler, guard=guard); step = 2
            expected = save_now("continuous_step2")
            atomic(run_dir/"QUALIFICATION_STAGE1.json", dict(status="AWAITING_NEW_PROCESS_RESTORE",
                   deployment_identity=did, platform=platform, identity=identity, first_metrics=first,
                   second_metrics=second, split_receipt=str(saved), expected_receipt=str(expected),
                   elapsed=elapsed(), first_attempt=owner["attempt"], first_pid=os.getpid()))
            emit("QUALIFICATION_STAGE1_SAVED", actual_optimizer_updates=2)
            return
        if mode == "qualify-resume":
            record = read(run_dir/"QUALIFICATION_STAGE1.json")
            if record["first_pid"] == os.getpid():
                raise ValueError("Qualification must restore in a second worker process")
            if str(checkpoint) != record["split_receipt"] or step != 1:
                raise ValueError("Restore the exact split_step1 generation")
            second = act.update(model, opt, sched, ds, sampler, guard=guard); step = 2
            actual = state.payload(step, model, opt, sched, sampler, identity, 0., platform)
            expected = load_capsule(Path(record["expected_receipt"]), identity, platform)
            fields = ("model", "optimizer", "scheduler", "sampler", "rng")
            comparisons = {k: state.fingerprint(actual[k]) == state.fingerprint(expected[k]) for k in fields}
            # Wall time is operational, not a deterministic learning state field.
            metric_equal = all(second[k] == record["second_metrics"][k] for k in second if k != "elapsed_s")
            if not all(comparisons.values()) or not metric_equal:
                atomic(run_dir/"QUALIFICATION.json", dict(status="FAIL", comparisons=comparisons,
                       metrics_equal=metric_equal, deployment_identity=did, platform=platform))
                raise ValueError("Two-process full-state continuation differs")
            save_now("restored_step2")
            result = dict(status="PASS", deployment_identity=did, platform=platform,
                          comparisons=comparisons, metrics_equal=True,
                          actual_optimizer_updates=3, formal_optimizer_updates=0,
                          seconds_per_update_observed=second["elapsed_s"],
                          reference_receipt=record["expected_receipt"], replay_receipt=last_receipt)
            atomic(run_dir/"QUALIFICATION.json", result)
            atomic(run_dir/"TERMINAL.json", dict(result, terminal_kind="QUALIFICATION_COMPLETE"))
            emit("QUALIFICATION_PASS", actual_optimizer_updates=3, formal_optimizer_updates=0)
            return
        if not checkpoint:
            save_now("initial_step0")
        last_save = time.monotonic()
        while step < 5000:
            if pause_requested or (run_dir/"STOP").exists() or elapsed() >= max_seconds:
                save_now("paused_"+str(step))
                emit("PAUSED", step=step, receipt=last_receipt, elapsed=elapsed())
                return
            # Checks inside an optimizer update may fail; no partial gradient state is committed.
            metrics = act.update(model, opt, sched, ds, sampler, guard=guard)
            step += 1
            emit("WORK_COMMITTED", step=step, sampled_windows=step*16, metrics=metrics, elapsed=elapsed())
            if step % 250 == 0 or step == 5000 or time.monotonic()-last_save >= 300:
                save_now("step_"+str(step))
                last_save = time.monotonic()
        result = dict(status="COMPLETE_FIXED_FINAL", step=step, sampled_windows=step*16,
                      checkpoint=last_receipt, identity=identity, elapsed=elapsed(),
                      student_learning_claim=False, evaluation="NOT_RUN")
        atomic(run_dir/"TERMINAL.json", result)
        emit("COMPLETE_FIXED_FINAL", **{k:v for k,v in result.items() if k != "status"})
    except BaseException as exc:
        emit("FAILED", step=step, error=repr(exc), last_committed_receipt=last_receipt,
             elapsed_lower_bound=prior_elapsed+time.monotonic()-anchor)
        # Failed formal attempts are closed. A VM loss has no such receipt and remains UNKNOWN.
        atomic(attempt/"FAILURE.json", dict(error=repr(exc), step=step, last_receipt=last_receipt))
        raise
    finally:
        signal.signal(signal.SIGINT, old_handler)
        if lock.exists() and read(lock) == owner:
            lock.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True, help="Explicit Drive run directory")
    p.add_argument("--mode", required=True, choices=("qualify-start", "qualify-resume", "train", "resume", "status", "pause"))
    p.add_argument("--model-id")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--qualification", type=Path)
    a = p.parse_args()
    if a.mode == "status":
        print(json.dumps(read(a.run/"STATUS.json"), indent=2)); return
    if a.mode == "pause":
        if not (a.run/"RUN.json").is_file():
            raise ValueError("No existing run to pause")
        (a.run/"STOP").touch(exist_ok=True)
        print("Pause requested; worker saves at next optimizer boundary."); return
    run(a.root, a.run, a.mode, a.model_id, a.checkpoint, a.qualification)


if __name__ == "__main__":
    main()

