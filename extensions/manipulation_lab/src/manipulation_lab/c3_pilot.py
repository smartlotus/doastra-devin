"""Frozen C3 development pilot dispatch and lightweight terminal control."""
import os
import shutil
import sys
import time

from .operator import CORE, launch, load_plan, pause, resume, selected_operation, verify_request
from .runtime import preflight
from .storage import ROOT, file_hash, inside, read_json
from .tui import duration, safe_json, snapshot

PLAN = ROOT / "configs/c3_home_pilot_20260924_001.json"
FREEZE = ROOT / "configs/c3_home_freeze_20260924_001.json"


def validate_freeze():
    frozen = read_json(FREEZE)
    if (frozen.get("schema_version") != "c3-home-pilot-freeze-v1"
            or frozen.get("plan") != PLAN.relative_to(ROOT).as_posix()
            or frozen.get("status") != "PREPARED_NOT_LAUNCHED"
            or frozen.get("expected_stages") != list(CORE)
            or frozen.get("spatial_permitted") is not False):
        raise ValueError("C3 launcher freeze identity mismatch")
    for relative, expected in frozen["sha256"].items():
        if file_hash(inside(relative)) != expected:
            raise ValueError(f"C3 frozen input/code drift: {relative}")
    plan = load_plan(PLAN)
    if (plan["purpose"] != "development_only" or plan["training"]["resource_scope"] != "manipulation_lab"
            or plan["collection"].get("reset_profile") != "c3_x_offset_v1"):
        raise ValueError("C3 launcher cannot dispatch another research profile")
    decision = read_json(ROOT / "reports/c3_offline_20260924/diagnostic_001/C3_OFFLINE_SUMMARY.json")
    if decision.get("selected_next_development_intervention") != "independent_x_displacement_demonstration_pilot":
        raise ValueError("C3 launcher does not match offline diagnostic decision")
    return plan


def _screen(view, message=""):
    operation = view["operation_state"] or {"status": "READY"}
    lines = ["CUBEPLACE C3 | x-coverage development pilot | " + time.strftime("%H:%M:%S"),
             "C1/C2 results are frozen. This pilot may collect, train and evaluate only after its gates pass.",
             f"Coordinator: {operation.get('status')}  Current stage: {operation.get('stage', '--')}",
             "P pause at a safe boundary | R resume the same identity after exit | Q close this display",
             "Closing the display leaves an active worker running; STOP is only requested by P.", ""]
    for row in view["rows"]:
        if row["stage"] == "spatial":
            continue
        lines.append(f"{row['stage']:9} {row['status']:18} {row['done']:4}/{row['total']:<4}  "
                     f"elapsed {duration(row.get('elapsed_seconds'))} / cap {duration(row.get('budget_seconds'))}  "
                     f"S/F {row.get('successes', '-')}/{row.get('failures', '-')}")
    if operation.get("error"):
        lines.extend(["", "ERROR: " + str(operation["error"])])
    if view.get("log_tail"):
        lines.extend(["", *view["log_tail"]])
    if message:
        lines.extend(["", "NOTICE: " + message])
    return "\n".join(lines)


def run_console(*, once=False):
    plan = validate_freeze()
    operation = selected_operation(PLAN)
    message = ""
    if not once and operation is None:
        preflight(render=True, scope="manipulation_lab", run=plan["collection"]["run"])
        result = launch(PLAN, CORE)
        operation = inside(result["operation"])
        message = "Core pilot dispatched; no spatial stage is part of this operation."
    elif operation is not None:
        verify_request(operation)
        message = "Existing frozen operation selected; it was not launched again."
    if once or not sys.stdin.isatty() or not sys.stdout.isatty():
        print(_screen(snapshot(PLAN), message))
        return
    if os.name != "nt":
        raise RuntimeError("Interactive C3 keys require Windows")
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
                view = snapshot(PLAN)
                width = max(65, shutil.get_terminal_size((105, 32)).columns - 1)
                screen = "\n".join(line[:width] for line in _screen(view, message).splitlines())
            except Exception as exc:
                screen = f"Monitor read error: {type(exc).__name__}: {exc}\nQ exits; retrying."
            print("\x1b[H\x1b[2J" + screen, end="", flush=True)
            deadline = time.monotonic() + 1
            while time.monotonic() < deadline:
                if not msvcrt.kbhit():
                    time.sleep(.05)
                    continue
                key = msvcrt.getwch().lower()
                if key == "q":
                    return
                if key not in ("p", "r"):
                    continue
                try:
                    operation = selected_operation(PLAN)
                    if operation is None:
                        raise ValueError("No C3 operation is selected")
                    verify_request(operation)
                    state = safe_json(operation / "state.json") or {}
                    if key == "r" and state.get("status") == "FAILED":
                        raise ValueError("Failed science/quality gate requires a new reviewed plan; resume refused")
                    result = pause(operation) if key == "p" else resume(operation)
                    message = str(result)
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                break
    finally:
        print("\x1b[?25h\n", end="", flush=True)
        ctypes.windll.kernel32.SetConsoleMode(handle, mode.value)
