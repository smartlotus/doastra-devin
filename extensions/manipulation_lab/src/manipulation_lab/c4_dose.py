"""Frozen C4 nested-dose ladder: terminal control for the manual launcher.

Single-factor dose contrast on the frozen x-offset queue: the recipe, optimiser seeds, home
resets and channel contract are the R2 ones; only `train_episode_manifest` changes between arms.
The ladder itself is executed by scripts/run_dose_matrix.py; this module freezes the identity
and renders a read-only console.
"""
import os
import shutil
import sys
import time

from .operator import load_plan, pause, resume, selected_operation, verify_request
from .runtime import preflight
from .storage import ROOT, file_hash, inside, read_json
from .tui import safe_json

TRAIN_CONFIG = ROOT / "configs/c4_dose_train_20260925_001.json"
FREEZE = ROOT / "configs/c4_dose_freeze_20260925_003.json"
DATASET = "datasets/c3_x_offset_20260924_001"
OUT = ROOT / "reports/c4_dose_20260925/experiment_003"
ESTIMATOR_GATE = ROOT / "reports/r1_contract_20260924/estimator_001/ESTIMATOR_GATE.json"
LEVELS = (4, 8, 12)
SEEDS = [875300, 875301, 875302, 875303]


def validate_freeze():
    frozen = read_json(FREEZE)
    if (frozen.get("schema_version") != "c4-dose-freeze-v1"
            or frozen.get("status") != "PREPARED_NOT_LAUNCHED"
            or frozen.get("expected_levels") != list(LEVELS)
            or frozen.get("spatial_permitted") is not False
            or frozen.get("home_seeds") != SEEDS):
        raise ValueError("C4 dose freeze identity mismatch")
    for relative, expected in frozen["sha256"].items():
        if file_hash(inside(relative)) != expected:
            raise ValueError(f"C4 frozen input/code drift: {relative}")
    recipe = read_json(TRAIN_CONFIG)
    if "train_episode_manifest" in recipe:
        raise ValueError("C4 frozen recipe must not carry a dose; dose comes from the manifest")
    if recipe.get("task_reference") != "goal_position_v1":
        raise ValueError("C4 dose ladder must keep the R2 channel contract")
    if file_hash(inside(DATASET) / "bundle.json") != frozen["dataset_bundle_file_sha256"]:
        raise ValueError("C4 dataset bundle differs from the frozen identity")
    if read_json(inside(DATASET) / "C3_COVERAGE_GATE.json")["status"] != "PASS":
        raise ValueError("C4 requires the frozen train-only dx coverage gate to pass")
    if read_json(ESTIMATOR_GATE)["status"] != "FAIL":
        raise ValueError("C4 requires the documented estimator-gate FAIL that keeps the est arm closed")
    return recipe


def _arm_line(level):
    path = OUT / f"DOSE_{level:03d}.json"
    if not path.exists():
        return "not run"
    arm = read_json(path)
    return "L1 %.4f, home %d/4, %s" % (arm["final_validation_l1"],
                                       arm["home"]["after"]["successes"], arm["budget_status"])


def _screen(message=""):
    lines = ["CUBEPLACE C3 C4 | nested dose ladder (4/8/12 episodes) | " + time.strftime("%H:%M:%S"),
             "One frozen recipe, one queue, one optimiser seed; only the training dose changes.",
             "Serial execution, no spatial stage, no re-run of a spent arm identity.",
             "Dose 4 : " + _arm_line(4), "Dose 8 : " + _arm_line(8), "Dose 12: " + _arm_line(12)]
    ladder = safe_json(OUT / "DOSE_LADDER.json")
    if ladder and ladder.get("arms"):
        lines.append("Ladder: " + ", ".join("%d->%d/4" % (arm["dose_level"],
                                                          arm["home"]["after"]["successes"])
                                            for arm in ladder["arms"]))
    if message:
        lines.extend(["", "NOTICE: " + message])
    return "\n".join(lines)

def run_console(*, once=False):
    validate_freeze()
    operation = selected_operation(TRAIN_CONFIG)
    message = ""
    if operation is not None:
        verify_request(operation)
        message = "Existing frozen operation selected; it was not launched again."
    if once or not sys.stdin.isatty() or not sys.stdout.isatty():
        print(_screen(message))
        return
    if os.name != "nt":
        raise RuntimeError("Interactive C4 keys require Windows")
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
                width = max(65, shutil.get_terminal_size((105, 32)).columns - 1)
                screen = "\n".join(line[:width] for line in _screen(message).splitlines())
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
                    operation = selected_operation(TRAIN_CONFIG)
                    if operation is None:
                        raise ValueError("No C4 operation is selected")
                    verify_request(operation)
                    result = pause(operation) if key == "p" else resume(operation)
                    message = str(result)
                except Exception as exc:
                    message = f"{type(exc).__name__}: {exc}"
                break
    finally:
        print("\x1b[?25h\n", end="", flush=True)
        ctypes.windll.kernel32.SetConsoleMode(handle, mode.value)



def run_ladder():
    """Execute the frozen dose ladder in a child process, then render the console."""
    import subprocess
    import sys as _sys
    preflight(render=True, scope="manipulation_lab",
              run=ROOT / ".runtime/training/c4_dose_004_20260925_003")
    validate_freeze()
    command = [_sys.executable, "-B", str(ROOT / "scripts/run_dose_matrix.py"),
               "--dataset", DATASET, "--levels", *[str(level) for level in LEVELS],
               "--train-config", str(TRAIN_CONFIG.relative_to(ROOT).as_posix()),
               "--manifest-dir", "configs/c4_dose_manifests_20260925_001",
               "--seeds", *[str(seed) for seed in SEEDS],
              "--out", "reports/c4_dose_20260925/experiment_003",
              "--freeze", str(FREEZE.relative_to(ROOT).as_posix()),
              "--suffix", "20260925_003"]
    completed = subprocess.run(command, cwd=ROOT)
    run_console(once=True)
    return completed.returncode
