"""Terminal views; the monitor is read-only and the launch menu uses explicit keys."""
import math
import os
from pathlib import Path
import shutil
import sys
import time

from .estimates import estimate
from .operator import STAGES, CORE, load_plan, targets, selected_operation, launch, pause, resume
from .runtime import owner_alive
from .storage import ROOT, file_hash, inside, read_json
from .telemetry import read_progress

LABELS = {"collect": "Expert collection", "prepare": "Dataset + audit", "train": "ACT training",
          "baseline": "Untrained baseline", "evaluate": "Trained home eval", "compare": "Paired report", "spatial": "Spatial (optional)"}
_SAMPLING_CHECKPOINT_CACHE = {}
_SAMPLING_TRACE_CACHE = {}


def duration(seconds):
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
        return "--"
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def safe_json(path):
    try:
        return read_json(path) if path.exists() else None
    except (OSError, ValueError):
        return None


def snapshot(plan_path):
    plan = load_plan(plan_path)
    costs = estimate(plan)
    paths = targets(plan)
    rows = []
    for stage in STAGES:
        path = paths[stage]
        row = {"stage": stage, "path": str(path), "status": "WAITING", "done": 0,
               "total": costs["stages"][stage]["units"], "elapsed_seconds": 0., "eta_seconds": None}
        row["budget_seconds"] = (plan["collection"]["max_seconds"] if stage == "collect" else
                                  plan["training"]["max_seconds"] if stage == "train" else
                                  plan["evaluation"]["spatial_max_seconds"] if stage == "spatial" else
                                  plan["evaluation"]["max_seconds"] if stage in ("baseline", "evaluate") else None)
        current = read_progress(path) if stage != "compare" and path.exists() else None
        if current:
            row.update(current, stage=stage)
            if current["status"] in ("RUNNING", "LOADING"):
                try:
                    alive = owner_alive(current)
                    row["status"] = ("STALE" if time.time() - current["updated_at"] > 30 else current["status"]) if alive else "INTERRUPTED"
                except Exception:
                    row["status"] = "IDENTITY_UNKNOWN"
            if row["done"] > 0 and row["status"] in ("RUNNING", "LOADING"):
                row["eta_seconds"] = row["elapsed_seconds"] / row["done"] * max(0, row["total"] - row["done"])
        elif stage == "collect":
            r = safe_json(path / "STATUS.json")
            if r:
                row.update(status="COMPLETE" if r["complete"] == r["expected"] else "PARTIAL", done=r["complete"], total=r["expected"], successes=r["successes"])
        elif stage == "prepare" and (path / "bundle.json").exists():
            row.update(status="COMPLETE", done=row["total"])
        elif stage == "train":
            r = safe_json(path / "TRAINING_REPORT.json")
            if r:
                if r.get("budget_contract_version") == 2:
                    active, cap = r.get("active_total_seconds"), row.get("budget_seconds")
                    if (isinstance(active, (int, float)) and isinstance(cap, (int, float))
                            and math.isfinite(active) and math.isfinite(cap)
                            and (r.get("budget_compliant") is False or active > cap)):
                        status = "BUDGET_OVERRUN"
                    elif (r.get("status") == "COMPLETE" and r.get("complete") is True
                          and r.get("budget_compliant") is True and r.get("validation_complete") is True):
                        status = "COMPLETE"
                    elif r.get("status") == "COMPLETE":
                        status = "BUDGET_STATUS_UNKNOWN"
                    else:
                        status = r.get("status", "BUDGET_STATUS_UNKNOWN")
                else:
                    status = "COMPLETE" if r["complete"] else "PARTIAL"
                row.update(status=status, done=r["steps"], total=r["planned"],
                           elapsed_seconds=r.get("active_total_seconds", r["seconds"]))
        elif stage in ("baseline", "evaluate", "spatial"):
            r = safe_json(path / "EVALUATION_REPORT.json")
            if r:
                successes = sum(c["successes"] for c in r["conditions"].values())
                row.update(status="COMPLETE" if r["complete"] else "PARTIAL", done=r["completed"], total=r["planned"], successes=successes)
        elif stage == "compare" and path.exists():
            row.update(status="COMPLETE", done=row["total"])
        rows.append(row)
    operation = selected_operation(plan_path)
    state = safe_json(operation / "state.json") if operation else None
    request = safe_json(operation / "request.json") if operation else None
    if state and request:
        from .storage import digest
        if request["plan_hash"] != digest(plan):
            state = {"status": "PLAN_CHANGED", "error": "Selected operation uses another frozen plan; open its saved request to inspect"}
        elif state.get("status") in ("RUNNING", "STARTING"):
            process = safe_json(operation / "process.json")
            if process and not owner_alive(process):
                state = {**state, "status": "INTERRUPTED"}
            stage = state.get("stage")
            for row in rows:
                if row["stage"] == stage and row["status"] == "WAITING":
                    row["status"] = state["status"]
    tail = []
    if state and state.get("log"):
        logfile = inside(state["log"])
        if logfile.exists():
            with open(logfile, "rb") as stream:
                stream.seek(max(0, logfile.stat().st_size - 1800))
                tail = stream.read().decode("utf-8", errors="replace").splitlines()[-3:]
    return {"plan": plan, "rows": rows, "estimates": costs, "operation": str(operation) if operation else None,
            "operation_state": state, "log_tail": tail, "read_at": time.time()}


def render(view, selected=0, controls=False, message="", width=118):
    plan, costs = view["plan"], view["estimates"]
    state = view["operation_state"] or {"status": "IDLE"}
    lines = [f"MANIPULATION LAB | {plan['name']} | {plan['purpose']} | {time.strftime('%H:%M:%S')}",
             "Manual launch console" if controls else "READ-ONLY MONITOR - opening/closing this window never starts or stops work",
             f"Coordinator: {state['status']}   Core estimate: {duration(costs['core_low_seconds'])} - {duration(costs['core_high_seconds'])}",
             f"Full estimate (includes spatial): {duration(costs['full_low_seconds'])} - {duration(costs['full_high_seconds'])}",
             "No concurrent GPU/render jobs. COMPLETE means finished, not learned.", "",
             "   Stage                 Status            Progress          Elapsed      ETA        S/F",
             "-" * min(width, 112)]
    for index, row in enumerate(view["rows"]):
        percent = row["done"] / row["total"] if row["total"] else 0
        bar = "#" * min(10, int(percent * 10)) + "." * max(0, 10 - int(percent * 10))
        result = f"{row.get('successes', '-')}/{row.get('failures', '-')}"
        marker = ">" if selected == index else " "
        if width >= 105:
            lines.append(f"{marker}{index + 1} {LABELS[row['stage']]:21} {row['status']:17} [{bar}] {row['done']:4}/{row['total']:<4} {duration(row['elapsed_seconds'])}  {duration(row.get('eta_seconds'))}  {result}")
        else:
            lines.append(f"{marker}{index + 1} {LABELS[row['stage']]:21} {row['status']:15} {row['done']:4}/{row['total']:<4} {duration(row['elapsed_seconds'])}")
    row = view["rows"][selected]
    cost = costs["stages"][row["stage"]]
    display_path = inside(row["path"]).relative_to(ROOT).as_posix()
    checkpoint = Path(row["checkpoint"]).name if row.get("checkpoint") else "--"
    lines += ["", f"Selected: {display_path}",
              f"Plan {duration(cost['low_seconds'])}-{duration(cost['high_seconds'])} | ETA {duration(row.get('eta_seconds'))} | cap {duration(row.get('budget_seconds'))}",
              f"Episode: {row.get('episode_step', '--')}/{row.get('episode_limit', '--')}   seed={row.get('seed', '--')}  condition={row.get('condition', '--')}  phase={row.get('phase', '--')}",
              f"Loss: {row.get('loss', '--')} | checkpoint: {checkpoint} | PID: {row.get('pid', '--')}",
              f"Operation: {Path(view['operation']).name if view['operation'] else 'not dispatched'}"]
    if state.get("error"):
        lines.append("ERROR: " + state["error"])
    lines += ["", *view["log_tail"], ""]
    if controls:
        lines += ["1-7 Select | F Launch selected | P Pause | R Resume | Q Exit",
                  "A Core 1-6 | E Full 1-7 (includes spatial budget)"]
    else:
        lines.append("1-7 Select | Q Exit monitor. Use the separate manual-launch console for controls.")
    if message:
        lines.append("NOTICE: " + message)
    return "\n".join(line[:width] for line in lines)


def run_tui(plan_path, *, controls=False, once=False):
    if once or not sys.stdin.isatty() or not sys.stdout.isatty():
        print(render(snapshot(plan_path), controls=controls, width=140))
        return
    if os.name != "nt":
        raise RuntimeError("Interactive keys currently require Windows; use --once for a snapshot")
    import ctypes
    import msvcrt
    handle = ctypes.windll.kernel32.GetStdHandle(-11)
    mode = ctypes.c_uint()
    ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode))
    ctypes.windll.kernel32.SetConsoleMode(handle, mode.value | 4)
    selected, message = 0, ""
    print("\x1b[?25l", end="", flush=True)
    try:
        while True:
            try:
                size = shutil.get_terminal_size((118, 36))
                screen = render(snapshot(plan_path), selected, controls, message, max(60, size.columns - 1))
                lines = screen.splitlines()
                if len(lines) >= size.lines:
                    lines = [line for line in lines if line.strip()]
                    if len(lines) >= size.lines:
                        lines = [line for line in lines if not line.startswith("Operation:")]
                    if len(lines) >= size.lines:
                        lines = lines[:max(10, size.lines - 4)] + lines[-3:]
                    screen = "\n".join(lines)
            except Exception as exc:
                screen = f"Monitor read error: {exc}\nQ Exit; retrying in one second."
            print("\x1b[H\x1b[2J" + screen, end="", flush=True)
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                if not msvcrt.kbhit():
                    time.sleep(.05)
                    continue
                key = msvcrt.getwch().lower()
                if key == "q":
                    return
                if key in "1234567":
                    selected = int(key) - 1
                    break
                if not controls:
                    continue
                try:
                    if key in ("f", "a", "e"):
                        result = launch(plan_path, [STAGES[selected]] if key == "f" else CORE if key == "a" else STAGES)
                    elif key in ("p", "r"):
                        operation = selected_operation(plan_path)
                        if operation is None:
                            raise ValueError("No explicit operation selected for this plan")
                        result = pause(operation) if key == "p" else resume(operation)
                    else:
                        continue
                    message = str(result)
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                break
    finally:
        print("\x1b[?25h\n", end="", flush=True)
        ctypes.windll.kernel32.SetConsoleMode(handle, mode.value)


def sampling_snapshot(spec_path):
    """Read both arms of one frozen sampling spec without controlling either run."""
    spec_path = inside(spec_path)
    spec = read_json(spec_path)
    if spec.get("schema_version") not in ("sampling-experiment-spec-v1", "sampling-experiment-spec-v2") or not spec.get("frozen"):
        raise ValueError("Sampling monitor requires a frozen sampling experiment spec")
    rows = []
    for arm in spec.get("arms", []):
        run = inside(arm["run_path"])
        row = {"arm": arm["name"], "run": run, "status": "WAITING", "done": 0,
               "total": spec.get("common_train_spec", {}).get("updates", 0),
               "budget_seconds": spec.get("common_train_spec", {}).get("max_seconds"),
               "elapsed_seconds": 0., "wall_seconds": None, "validation_l1": None,
               "budget_compliant": None, "budget_contract_version": None,
               "eta_seconds": None, "checkpoint_step": None,
               "checkpoint_status": "NONE", "trace_status": "NONE", "sample_counts": {}}
        progress_row = read_progress(run) if run.exists() else None
        report = safe_json(run / "TRAINING_REPORT.json") if run.exists() else None
        if progress_row:
            row.update(done=progress_row.get("done", 0), total=progress_row.get("total", row["total"]),
                       elapsed_seconds=progress_row.get("active_total_seconds", progress_row.get("elapsed_seconds", 0.)),
                       wall_seconds=progress_row.get("wall_seconds"),
                       budget_compliant=progress_row.get("budget_compliant"),
                       budget_contract_version=progress_row.get("budget_contract_version"),
                       pid=progress_row.get("pid"), updated_at=progress_row.get("updated_at"))
            status = progress_row.get("status", "UNKNOWN")
            if status in ("RUNNING", "LOADING"):
                try:
                    alive = owner_alive(progress_row)
                    age = time.time() - progress_row.get("updated_at", 0.)
                    row["status"] = "STALE" if alive and age > 30 else status if alive else "INTERRUPTED"
                except Exception:
                    row["status"] = "IDENTITY_UNKNOWN"
            elif status in ("PAUSED", "FAILED", "COMPLETE", "BUDGET_EXHAUSTED", "BUDGET_OVERRUN"):
                row["status"] = status
            else:
                row["status"] = status
        if report:
            live = progress_row and progress_row.get("status") in ("RUNNING", "LOADING")
            row.update(
                done=progress_row.get("done", report.get("steps", 0)) if live else report.get("steps", 0),
                total=progress_row.get("total", report.get("planned", row["total"])) if live else report.get("planned", row["total"]),
                elapsed_seconds=(progress_row.get("active_total_seconds", progress_row.get("elapsed_seconds", 0.))
                                 if live else report.get("active_total_seconds", report.get("seconds", 0.))),
                wall_seconds=progress_row.get("wall_seconds") if live else report.get("wall_seconds"),
                validation_l1=None if live else report.get("final_validation_l1"),
                budget_compliant=report.get("budget_compliant"),
                budget_contract_version=report.get("budget_contract_version"))
            if not live:
                report_status = report.get("status")
                if report.get("budget_contract_version") == 2:
                    active, cap = row["elapsed_seconds"], row["budget_seconds"]
                    has_budget = (isinstance(active, (int, float)) and not isinstance(active, bool)
                                  and math.isfinite(active) and isinstance(cap, (int, float))
                                  and not isinstance(cap, bool) and math.isfinite(cap))
                    if not has_budget:
                        row["status"] = "BUDGET_STATUS_UNKNOWN"
                    elif report.get("budget_compliant") is False or active > cap:
                        row["status"] = "BUDGET_OVERRUN"
                    elif report_status == "COMPLETE" and not (
                            report.get("complete") is True and report.get("updates_complete") is True
                            and report.get("checkpoint_committed") is True and
                            report.get("validation_complete") is True and
                            report.get("budget_compliant") is True and
                            isinstance(report.get("final_validation_l1"), (int, float)) and
                            not isinstance(report.get("final_validation_l1"), bool) and
                            math.isfinite(report["final_validation_l1"])):
                        row["status"] = "BUDGET_STATUS_UNKNOWN"
                    else:
                        row["status"] = (report_status if report_status in
                                         ("COMPLETE", "PAUSED", "FAILED", "BUDGET_EXHAUSTED", "BUDGET_OVERRUN")
                                         else "BUDGET_STATUS_UNKNOWN")
                elif report.get("complete"):
                    cap, seconds = row.get("budget_seconds"), report.get("seconds")
                    row["status"] = ("COMPLETE" if isinstance(cap, (int, float)) and
                                     isinstance(seconds, (int, float)) and seconds <= cap
                                     else "BUDGET_STATUS_UNKNOWN")
                else:
                    row["status"] = "PAUSED" if report.get("paused") else "BUDGET_EXHAUSTED"
        if (run / "STOP").exists() and row["status"] not in ("COMPLETE", "FAILED", "BUDGET_EXHAUSTED", "BUDGET_OVERRUN"):
            row["status"] = "PAUSE_REQUESTED" if row["status"] in ("RUNNING", "LOADING", "STALE") else "PAUSED"
        if row["done"] and row["status"] in ("RUNNING", "LOADING"):
            row["eta_seconds"] = row["elapsed_seconds"] / row["done"] * max(0, row["total"] - row["done"])
        latest = safe_json(run / "LATEST.json") if run.exists() else None
        if latest:
            checkpoint = inside(run / latest["path"])
            receipt = safe_json(checkpoint / "checkpoint.json")
            row["checkpoint_step"] = latest.get("step")
            if receipt and (checkpoint / "state.pt").is_file():
                state_path = checkpoint / "state.pt"
                stat = state_path.stat()
                cache_key = (stat.st_size, stat.st_mtime_ns, receipt.get("sha256"))
                prior = _SAMPLING_CHECKPOINT_CACHE.get(str(state_path))
                if prior and prior[0] == cache_key:
                    checkpoint_status = prior[1]
                else:
                    checkpoint_status = "VALID" if file_hash(state_path) == receipt.get("sha256") else "CORRUPT"
                    _SAMPLING_CHECKPOINT_CACHE[str(state_path)] = (cache_key, checkpoint_status)
                row["checkpoint_status"] = checkpoint_status
            else:
                row["checkpoint_status"] = "INCOMPLETE"
        trace_path = run / "SAMPLING_TRACE.json"
        if run.exists() and trace_path.is_file():
            stat = trace_path.stat()
            cache_key = (stat.st_size, stat.st_mtime_ns)
            prior = _SAMPLING_TRACE_CACHE.get(str(trace_path))
            if prior and prior[0] == cache_key:
                trace_summary = prior[1]
            else:
                trace = safe_json(trace_path) or {}
                counts = {"uniform": 0, "motion": 0}
                for update in trace.get("updates", []):
                    for sample in update.get("samples", []):
                        branch = sample.get("branch")
                        if branch in counts:
                            counts[branch] += 1
                trace_summary = {"status": trace.get("status", "UNKNOWN"),
                                 "updates_recorded": trace.get("updates_recorded", 0),
                                 "sample_counts": counts}
                _SAMPLING_TRACE_CACHE[str(trace_path)] = (cache_key, trace_summary)
            row["trace_status"] = trace_summary["status"]
            row["updates_recorded"] = trace_summary["updates_recorded"]
            row["sample_counts"] = trace_summary["sample_counts"]
        failure = safe_json(run / "FAILURE.json") if run.exists() else None
        if failure:
            row["failure"] = {"type": failure.get("type"), "step": failure.get("step")}
            if row["status"] not in ("COMPLETE", "BUDGET_EXHAUSTED", "BUDGET_OVERRUN"):
                row["status"] = "FAILED"
        rows.append(row)
    return {"spec_path": str(spec_path), "experiment_id": spec.get("experiment_id"), "rows": rows,
            "read_at": time.time()}


def render_sampling(view, width=118):
    lines = [f"SAMPLING EXPERIMENT | {view['experiment_id']} | {time.strftime('%H:%M:%S')}",
             "READ-ONLY MONITOR - closing this window never pauses, resumes, or launches work", "",
             "Arm             Status           Progress       Active/Cap   Wall     ETA          Checkpoint       Trace      Val-L1"]
    lines.append("-" * min(width, 112))
    for row in view["rows"]:
        progress_text = f"{row['done']}/{row['total']}"
        checkpoint_text = f"{row['checkpoint_step']}:{row['checkpoint_status']}" if row["checkpoint_step"] is not None else row["checkpoint_status"]
        cap = duration(row.get("budget_seconds"))
        wall_text = duration(row.get("wall_seconds"))
        validation_value = row.get("validation_l1")
        validation_text = (f"{validation_value:.4f}" if isinstance(validation_value, (int, float))
                           and not isinstance(validation_value, bool) and math.isfinite(validation_value) else "--")
        line = (f"{row['arm']:15} {row['status']:16} {progress_text:12} {duration(row['elapsed_seconds'])}/{cap:8} "
                f"{wall_text:8} {duration(row.get('eta_seconds')):12} {checkpoint_text:16} {row['trace_status']:10} {validation_text:8}")
        lines.append(line[:width])
        counts = row.get("sample_counts", {})
        lines.append(f"  samples: uniform={counts.get('uniform', 0)} motion={counts.get('motion', 0)}"[:width])
        if row.get("failure"):
            lines.append(f"  failure: {row['failure']['type']} at step {row['failure']['step']}"[:width])
    lines += ["", "Pause: run.ps1 pause --% --run <exact-arm-run>",
              "Resume after the worker exits: run.ps1 train-resume --% --run <same-exact-arm-run>", "Q exits monitor only."]
    return "\n".join(line[:width] for line in lines)


def run_sampling_tui(spec_path, *, once=False, refresh_seconds=1.0):
    """Lightweight read-only two-arm monitor; pause/resume use exact-run CLI controls."""
    if once or not sys.stdin.isatty() or not sys.stdout.isatty():
        print(render_sampling(sampling_snapshot(spec_path), width=140))
        return
    if os.name != "nt":
        raise RuntimeError("Interactive sampling monitor keys currently require Windows; use --once for a snapshot")
    import ctypes
    import msvcrt
    handle = ctypes.windll.kernel32.GetStdHandle(-11)
    mode = ctypes.c_uint()
    ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode))
    ctypes.windll.kernel32.SetConsoleMode(handle, mode.value | 4)
    print("\x1b[?25l", end="", flush=True)
    try:
        while True:
            try:
                size = shutil.get_terminal_size((118, 30))
                screen = render_sampling(sampling_snapshot(spec_path), max(60, size.columns - 1))
            except Exception as exc:
                screen = f"Monitor read error: {exc}\nQ exits; retrying shortly."
            print("\x1b[H\x1b[2J" + screen, end="", flush=True)
            deadline = time.monotonic() + max(.2, refresh_seconds)
            while time.monotonic() < deadline:
                if msvcrt.kbhit() and msvcrt.getwch().lower() == "q":
                    return
                time.sleep(.05)
    finally:
        print("\x1b[?25h\n", end="", flush=True)
        ctypes.windll.kernel32.SetConsoleMode(handle, mode.value)
