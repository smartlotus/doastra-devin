"""Short CPU checks are separate from exclusive GPU/render preflight."""
import os
import subprocess
import signal
import threading

from .storage import PROJECT, ROOT, inside, read_json, write_json


class Blocked(RuntimeError):
    pass


class PauseRequested(Blocked):
    pass


_signal_stop = threading.Event()


def install_stop_handlers():
    def request_stop(_signum, _frame):
        _signal_stop.set()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, request_stop)


def is_observer(command):
    # Script-based read-only monitors (e.g. the N9 line's n9_monitor.py) are
    # observers too: they occupy no GPU compute and must not trip the research
    # keyword scan during exclusive render arbitration.
    if any(part.replace("\\", "/").endswith("scripts/n9_monitor.py") for part in command):
        return True
    try:
        i = command.index("-m")
        module, action = command[i + 1:i + 3]
    except (ValueError, IndexError):
        return False
    if module == 'manipulation_lab.cubeplace_monitor':
        return True
    if module == 'manipulation_lab.cubeplace_control' and action == 'preview':
        return True
    if module == 'manipulation_lab' and action == 'cubeplace-observe':
        return True
    if module == 'manipulation_lab' and action == 'cubeplace-control' and len(command) > i + 3 and command[i + 3] == 'preview':
        return True
    if module == 'manipulation_lab' and action in ('horizon-control', 'placement-control') and len(command) > i + 3 and command[i + 3] in ('preview', 'monitor', 'status'):
        return True
    return (module == "manipulation_lab" and action in {
        "monitor", "sampling-monitor", "compare-sampling", "launch-menu", "operator-worker", "operator-launch", "operator-resume",
        "operator-pause", "operator-status", "estimate", "status", "preflight"}) or (
        module == "spatial" and action in {"tui", "status"})


def process_inventory():
    import psutil
    own = psutil.Process()
    excluded = {own.pid}
    ancestor = own
    while True:
        try:
            ancestor = ancestor.parent()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break  # A disappearing ancestor is not evidence that another compute worker exists.
        if ancestor is None or ancestor.pid in excluded:
            break
        excluded.add(ancestor.pid)
    result = []
    for proc in psutil.process_iter(["pid", "name"]):
        if proc.pid in excluded or "python" not in (proc.info["name"] or "").lower():
            continue
        row = {"pid": proc.pid}
        try:
            row.update(created=proc.create_time(), command=proc.cmdline())
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            row["command"] = None
        result.append(row)
    return result


def preflight(*, render=False, scope="shared_project", run=None):
    if scope not in ("shared_project", "manipulation_lab"):
        raise ValueError("Unknown resource scope")
    if scope == "manipulation_lab":
        state = {
            "scope": scope,
            "branch_stop": (ROOT / ".runtime/STOP").exists(),
            "run_stop": stop_path(run).exists() if run is not None else False,
            "render_requested": render,
        }
        if state["branch_stop"] or state["run_stop"]:
            raise Blocked("Manipulation-lab STOP is active")
        if render:
            gpu = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True)
            try:
                state["gpu_utilization_percent"] = int(gpu.stdout.strip().splitlines()[0])
            except (IndexError, ValueError) as exc:
                raise Blocked("Cannot parse manipulation-lab GPU utilization") from exc
            apps = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10, check=True)
            active = []
            for line in apps.stdout.splitlines():
                fields = [part.strip() for part in line.split(",", 1)]
                if len(fields) != 2:
                    continue
                try:
                    pid = int(fields[0])
                except ValueError:
                    continue
                name = os.path.basename(fields[1]).lower()
                if pid != os.getpid() and name != "chatgpt.exe":
                    active.append({"pid": pid, "process_name": name})
            state["other_gpu_compute_processes"] = active
            if state["gpu_utilization_percent"] != 0 or active:
                raise Blocked("Manipulation-lab requires an idle GPU compute window")
        return state
    lock = PROJECT / ".runtime/campaign.lock"
    state = {"main_stop": (PROJECT / "STOP").exists(),
             "main_lock": read_json(lock) if lock.exists() else None,
             "python_processes": process_inventory(), "render_requested": render}
    if render:
        if state["main_stop"] or state["main_lock"]:
            raise Blocked("Main project STOP/lock exists; exclusive render check refused")
        horizon = os.environ.get('MANIPULATION_LAB_HORIZON_PLAN')
        if horizon:
            from .horizon_runtime import load_plan, resource_preflight
            state['gpu_admission'] = resource_preflight(load_plan(horizon), inventory=state['python_processes'])
            return state
        profile = os.environ.get('MANIPULATION_LAB_RESOURCE_PROFILE')
        if profile:
            from .cubeplace_resources import calibrated_preflight
            state['gpu_admission'] = calibrated_preflight(profile, inventory=state['python_processes'])
            return state
        unknown = [r["pid"] for r in state["python_processes"] if not r["command"]]
        research = [r["pid"] for r in state["python_processes"] if r["command"] and not is_observer(r["command"]) and
                    any(k in " ".join(r["command"]).lower() for k in ("spatial", "train", "eval", "n9", "manipulation_lab"))]
        if unknown or research:
            raise Blocked(f"Cannot establish exclusive GPU/render ownership: unknown={unknown}, research={research}")
        proc = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=10, check=True)
        if proc.stdout.strip():
            raise Blocked("Another compute process is listed by nvidia-smi")
    return state


class RunLock:
    """One writer per lab; stale locks are diagnosed, never silently removed."""
    def __init__(self, run):
        self.run = str(inside(run))
        self.path = ROOT / ".runtime/worker.lock"
        self.acquired = False

    def __enter__(self):
        import psutil
        self.token = {"pid": os.getpid(), "created": psutil.Process().create_time(), "run": self.run}
        try:
            write_json(self.path, self.token)
        except FileExistsError as exc:
            raise Blocked(f"Lab worker lock exists: {self.path}; inspect PID and creation time") from exc
        self.acquired = True
        return self

    def __exit__(self, *_):
        if self.acquired and self.path.exists() and read_json(self.path) == self.token:
            self.path.unlink()


def stop_path(run):
    return inside(run) / "STOP"


def device_identity():
    """Torch/NVIDIA device facts for run evidence. Never raises; never allocates a session."""
    identity = {"cuda_requested_devices": []}
    try:
        import torch
        identity["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            identity["torch_cuda_version"] = torch.version.cuda
            identity["cuda_requested_devices"] = [torch.cuda.get_device_name(index)
                                                  for index in range(torch.cuda.device_count())]
    except Exception as exc:                                   # pragma: no cover - diagnostics only
        identity["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        listed = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                timeout=10, check=True)
        identity["nvidia_smi_gpus"] = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    except Exception as exc:                                   # pragma: no cover - diagnostics only
        identity["nvidia_smi_error"] = f"{type(exc).__name__}: {exc}"
    return identity


def require_dedicated_gpu(device):
    """Fail closed: a CUDA request must resolve to the NVIDIA discrete GPU, never the iGPU.

    Returns the recorded device identity. `device == "cpu"` is allowed (CPU tests) and simply
    reports that no CUDA device was used.
    """
    identity = device_identity()
    if device != "cuda":
        return {"device": device, "torch_cuda_used": False, "available": identity}
    import torch
    if not torch.cuda.is_available():
        raise Blocked("CUDA requested but torch reports no CUDA device; refusing an implicit fallback")
    name = torch.cuda.get_device_name(0)
    if "nvidia" not in name.lower():
        raise Blocked(f"Refusing non-NVIDIA compute device for CUDA work: {name}")
    listed = identity.get("nvidia_smi_gpus") or []
    if listed and not any(name.lower() in entry.lower() for entry in listed):
        raise Blocked(f"torch device {name} is not listed by nvidia-smi {listed}")
    return {"device": "cuda", "torch_device_name": name, "torch_cuda_version": torch.version.cuda,
            "nvidia_smi_gpus": listed}


def should_stop(run, *, scope="shared_project"):
    if scope not in ("shared_project", "manipulation_lab"):
        raise ValueError("Unknown stop scope")
    operator_stop = os.environ.get("MANIPULATION_LAB_STOP")
    local = (_signal_stop.is_set() or (bool(operator_stop) and inside(operator_stop).exists())
             or stop_path(run).exists())
    if scope == "manipulation_lab":
        return local or (ROOT / ".runtime/STOP").exists()
    return local or (PROJECT / "STOP").exists() or (PROJECT / ".runtime/campaign.lock").exists()


def owner_alive(token):
    import psutil
    try:
        return abs(psutil.Process(token["pid"]).create_time() - token["created"]) < .01
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, KeyError):
        raise Blocked("Cannot verify recorded process identity")


def archive_dead_worker_lock(run):
    """Only an explicit recovery may archive a verified dead worker's own lock."""
    path = ROOT / ".runtime/worker.lock"
    if not path.exists():
        return None
    token = read_json(path)
    if token.get("run") != str(inside(run)) or owner_alive(token):
        raise Blocked("Worker lock is live or belongs to another run")
    from .storage import digest
    archive = ROOT / ".runtime/control/recovered_locks" / (digest(token) + ".json")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if read_json(path) != token or owner_alive(token):
        raise Blocked("Worker identity changed during recovery")
    path.rename(archive)
    return str(archive)
