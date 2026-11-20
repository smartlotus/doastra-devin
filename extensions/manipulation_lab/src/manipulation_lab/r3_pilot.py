"""Frozen R3 object-side reference experiment: dispatch, terminal control and stage report.

R2 widened `observation.state` with the goal position and both pre-registered development
signals stayed false, which localised the failure on the object side: dy is a near-constant
offset a bias can fit, while dx is a signed difference that requires locating the cube, and
the cube exists only as small, arm-occluded pixels. R3 keeps R2's goal channel and adds the
object's planar position (same simulator-geometry access), making the signed object-to-goal
displacement linearly computable from the state.

Data, split, model recipe, optimiser seeds and home resets are unchanged; collection and data
preparation are not part of this operation.
"""
import os
import shutil
import sys
import time

from .dataset import TASK_REFERENCE_CONTRACTS
from .operator import launch, load_plan, pause, resume, selected_operation, verify_request
from .runtime import preflight
from .storage import ROOT, file_hash, inside, read_json, write_json
from .tui import duration, safe_json, snapshot

PLAN = ROOT / "configs/c3_r3_plan_20260925_002.json"
FREEZE = ROOT / "configs/c3_r3_freeze_20260925_002.json"
STAGES = ("train", "baseline", "evaluate", "compare")
OUT = ROOT / "reports/r3_contract_20260925/experiment_002/HOME_STAGE_REPORT.json"
ESTIMATOR_GATE = ROOT / "reports/r1_contract_20260924/estimator_001/ESTIMATOR_GATE.json"


def validate_freeze():
    frozen = read_json(FREEZE)
    if (frozen.get("schema_version") != "c3-r3-contract-freeze-v1"
            or frozen.get("plan") != PLAN.relative_to(ROOT).as_posix()
            or frozen.get("status") != "PREPARED_NOT_LAUNCHED"
            or frozen.get("expected_stages") != list(STAGES)
            or frozen.get("spatial_permitted") is not False):
        raise ValueError("R3 launcher freeze identity mismatch")
    for relative, expected in frozen["sha256"].items():
        if file_hash(inside(relative)) != expected:
            raise ValueError(f"R3 frozen input/code drift: {relative}")
    plan = load_plan(PLAN)
    training = plan["training"]
    contract = TASK_REFERENCE_CONTRACTS[training["task_reference"]]
    if (plan["purpose"] != "development_only" or training["resource_scope"] != "manipulation_lab"
            or training["task_reference"] != "goal_object_position_v1"
            or contract["access"] != "simulator_geometry"
            or contract.get("concat_into") != "observation.state"):
        raise ValueError("R3 launcher cannot dispatch another contract or profile")
    if file_hash(inside(plan["dataset"]) / "bundle.json") != frozen["dataset_bundle_file_sha256"]:
        raise ValueError("R3 dataset bundle differs from the frozen identity")
    if read_json(inside(plan["dataset"]) / "C3_COVERAGE_GATE.json")["status"] != "PASS":
        raise ValueError("R3 requires the frozen train-only dx coverage gate to pass")
    if read_json(ESTIMATOR_GATE)["status"] != "FAIL":
        raise ValueError("R3 requires the documented estimator-gate FAIL that keeps the est arm closed")
    return plan


def _screen(view, message=""):
    operation = view["operation_state"] or {"status": "READY"}
    lines = ["CUBEPLACE C3 R3 | object-side reference contract | " + time.strftime("%H:%M:%S"),
             "R2's goal channel failed to move dx; R3 adds the cube's planar position onto",
             "observation.state. Same data, split, seeds and home resets. No spatial.",
             f"Coordinator: {operation.get('status')}  Current stage: {operation.get('stage', '--')}",
             "P pause at a safe boundary | R resume the same identity after exit | Q close this display",
             "Closing the display leaves an active worker running; STOP is only requested by P.", ""]
    for row in view["rows"]:
        if row["stage"] in ("collect", "prepare", "spatial"):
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
        preflight(render=False, scope="manipulation_lab", run=plan["training_run"])
        result = launch(PLAN, STAGES)
        operation = inside(result["operation"])
        message = "R3 contract contrast dispatched; no spatial stage is part of this operation."
    elif operation is not None:
        verify_request(operation)
        message = "Existing frozen operation selected; it was not launched again."
    if once or not sys.stdin.isatty() or not sys.stdout.isatty():
        print(_screen(snapshot(PLAN), message))
        return
    if os.name != "nt":
        raise RuntimeError("Interactive R3 keys require Windows")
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
                        raise ValueError("No R3 operation is selected")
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


def write_r3_report():
    """Stage-level report for the R3 contrast; WAITING until both arms are committed."""
    validate_freeze()
    from .c3_home_report import episode_stages
    from .evaluation import eval_report
    from .operator import targets
    from .specs import TaskSpec
    plan = load_plan(PLAN)
    paths = targets(plan)
    if OUT.exists():
        return read_json(OUT)
    for stage in ("baseline", "evaluate"):
        if not (paths[stage] / "manifest.json").is_file():
            return {"status": "WAITING", "reason": f"Missing R3 {stage} manifest"}
    baseline, trained = eval_report(paths["baseline"]), eval_report(paths["evaluate"])
    if not baseline["complete"] or not trained["complete"] or not paths["compare"].is_file():
        return {"status": "WAITING",
                "reason": "Frozen baseline, trained evaluation and comparison have not all completed"}
    model_report = read_json(paths["train"] / "TRAINING_REPORT.json")
    if not model_report["complete"] or model_report["steps"] != plan["training"]["updates"]:
        raise ValueError("R3 training is not complete")
    if read_json(paths["prepare"] / "C3_COVERAGE_GATE.json")["status"] != "PASS":
        raise ValueError("R3 coverage gate failed")
    spec = TaskSpec(**read_json(paths["train"] / "manifest.json")["identity"]["code"]["spec"])
    rows = {}
    for stage in ("baseline", "evaluate"):
        run = paths[stage]
        manifest = read_json(run / "manifest.json")
        rows[stage] = [episode_stages(run / "episodes" / f"{index:03d}", manifest, spec)
                       for index in range(len(plan["evaluation"]["seeds"]))]
        if [row["seed"] for row in rows[stage]] != plan["evaluation"]["seeds"]:
            raise ValueError("R3 home reset schedule differs from frozen plan")
    counts = {stage: {name: sum(int(row["milestones"][name]) for row in stage_rows)
                      for name in stage_rows[0]["milestones"]}
              for stage, stage_rows in rows.items()}
    contract = TASK_REFERENCE_CONTRACTS[plan["training"]["task_reference"]]
    result = {"schema_version": "r3-home-stage-report-v1", "status": "complete_development_contrast",
              "plan_sha256": file_hash(PLAN), "dataset_bundle_sha256": frozen_bundle_hash(),
              "training_report_sha256": file_hash(paths["train"] / "TRAINING_REPORT.json"),
              "baseline_report_sha256": file_hash(paths["baseline"] / "EVALUATION_REPORT.json"),
              "trained_report_sha256": file_hash(paths["evaluate"] / "EVALUATION_REPORT.json"),
              "paired_report_sha256": file_hash(paths["compare"]),
              "channel_liveness": {"state_vector_shape": (6 + sum(contract["shape"]),),
                                   "guard_test": "tests_learning/test_task_reference_r3.py::"
                                                 "test_channel_actually_changes_the_policy_architecture"},
              "contract": {"task_reference": plan["training"]["task_reference"], "access": contract["access"],
                           "concat_into": contract["concat_into"],
                           "single_factor_change": "observation.state widened by the object planar "
                                                   "position on top of the R2 goal channel"},
              "reuse": {"dataset": str(paths["prepare"]), "training_seed": plan["training"]["seed"],
                        "sampler_seed": plan["training"]["sampler_seed"],
                        "home_seeds": plan["evaluation"]["seeds"],
                        "declaration": "same data, split, seeds and home resets as the C3 pilot and R2; "
                                       "not an independent confirmation"},
              "training": {"steps": model_report["steps"], "complete": model_report["complete"],
                           "initial_validation_l1": model_report["initial_validation_l1"],
                           "final_validation_l1": model_report["final_validation_l1"],
                           "budget_status": model_report["budget_status"]},
              "reset_count_per_arm": len(plan["evaluation"]["seeds"]), "rows": rows, "milestone_counts": counts,
              "interpretation": "Development-only contract contrast with one training seed, reused "
                                "data/seeds and a simulator-geometry reference; it cannot confirm "
                                "learning, isolate queue/dose effects, or establish spatial generalization."}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUT, result)
    return result


def frozen_bundle_hash():
    return read_json(FREEZE)["dataset_bundle_file_sha256"]
