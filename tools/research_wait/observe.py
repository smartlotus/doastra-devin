"""Independent, read-only experiment observation; no model, Codex or scheduler API."""
from __future__ import annotations
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone

import psutil  # Already present in the project's existing Python runtime.

ROOT = Path(__file__).resolve().parents[2]
CODES = dict(COMPLETE=0, FAILED=10, PAUSED=11, PROCESS_EXITED=12,
             OBSERVATION_TIMEOUT=13, IDENTITY_MISMATCH=14, OBSERVATION_ERROR=15)


def utc(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def inside(path):
    path = Path(path).resolve(); path.relative_to(ROOT)
    return path


def alive(token):
    if not token: return False
    try: return abs(psutil.Process(int(token["pid"])).create_time() - float(token["created"])) < .01
    except psutil.NoSuchProcess: return False


def delay(elapsed, estimate, previous, minimum=300., maximum=3600., fallback=1800.):
    """ETA is an estimate, not a worker deadline. Overrun backs off, not speeds up."""
    if estimate is None: value = fallback
    elif elapsed < estimate: value = (estimate - elapsed) / 2
    else: value = minimum if previous is None else previous * 2
    return min(maximum, max(minimum, value))


class ProcessEvent:
    """Hold the exact Windows process object; PID reuse cannot change this handle."""
    def __init__(self, token):
        self.token = token; self.handle = None; self.missing = False; self.code = None
        try:
            process = psutil.Process(token["pid"])
            if abs(process.create_time() - token["created"]) >= .01:
                raise ValueError("worker PID creation time differs")
        except psutil.NoSuchProcess:
            self.missing = True; return
        self.process = process
        if os.name == "nt":
            from ctypes import wintypes as w
            self.k = ctypes.WinDLL("kernel32", use_last_error=True)
            self.k.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
            self.k.OpenProcess.restype = w.HANDLE
            self.k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
            self.k.WaitForSingleObject.restype = w.DWORD
            self.k.GetExitCodeProcess.argtypes = [w.HANDLE, ctypes.POINTER(w.DWORD)]
            self.k.GetExitCodeProcess.restype = w.BOOL
            self.k.GetProcessTimes.argtypes = [w.HANDLE] + [ctypes.POINTER(w.FILETIME)] * 4
            self.k.GetProcessTimes.restype = w.BOOL
            self.k.CloseHandle.argtypes = [w.HANDLE]
            self.k.CloseHandle.restype = w.BOOL
            self.handle = self.k.OpenProcess(0x100000 | 0x1000, False, token["pid"])
            if not self.handle:
                if ctypes.get_last_error() == 87: self.missing = True; return
                raise ctypes.WinError(ctypes.get_last_error())
            times = [w.FILETIME() for _ in range(4)]
            if not self.k.GetProcessTimes(self.handle, *(ctypes.byref(t) for t in times)):
                self.close(); raise ctypes.WinError(ctypes.get_last_error())
            created = ((times[0].dwHighDateTime << 32) + times[0].dwLowDateTime) / 1e7 - 11644473600
            if abs(created - token["created"]) >= .01:
                self.close(); raise ValueError("opened process object has different creation time")

    def wait(self, seconds):
        if self.missing: return True
        if self.handle:
            result = self.k.WaitForSingleObject(self.handle, max(0, min(0xFFFFFFFE, math.ceil(seconds * 1000))))
            if result == 258: return False
            if result != 0: raise ctypes.WinError(ctypes.get_last_error())
            from ctypes import wintypes as w
            value = w.DWORD()
            if self.k.GetExitCodeProcess(self.handle, ctypes.byref(value)): self.code = int(value.value)
            return True
        try: self.code = self.process.wait(timeout=seconds); return True
        except psutil.TimeoutExpired: return False

    def close(self):
        if self.handle: self.k.CloseHandle(self.handle); self.handle = None


def snapshot(spec):
    run = Path(spec["run"]); result = {}; errors = []
    for name in ("PIPELINE_STATE.json", "MANIFEST.json", "RESULT.json", "budget_ledger.json", "BUDGET.json", "heartbeat.json"):
        path = run / name
        try:
            value = read(path) if path.exists() else None
            if value is not None and not isinstance(value, dict): raise ValueError("expected JSON object")
            result[name] = value
        except (OSError, ValueError) as exc:
            result[name] = None; errors.append(dict(file=name, error=str(exc)[:240]))
    bindings = [v["contract_digest"] for v in result.values() if v and "contract_digest" in v]
    for name in ("PIPELINE_STATE.json", "MANIFEST.json", "RESULT.json"):
        if result[name] is not None and result[name].get("contract_digest") != spec["contract_digest"]:
            raise ValueError("missing or changed contract binding in " + name)
    if any(value != spec["contract_digest"] for value in bindings):
        raise ValueError("saved experiment contract identity differs")
    result["identity_observed"] = bool(bindings)
    result["read_errors"] = errors
    return result


def terminal(s, exited):
    if not exited: return None
    state = s["PIPELINE_STATE.json"] or s.get("BUDGET.json") or {}; result = s["RESULT.json"] or {}
    ledger = s["budget_ledger.json"] or s.get("BUDGET.json") or {}
    if s["read_errors"]: return None
    if state.get("status") == "COMPLETE" and result.get("status") == "COMPLETE" and not ledger.get("session_open"):
        return "COMPLETE"
    if str(state.get("status", "")).startswith(("FAILED", "INCOMPLETE")): return "FAILED"
    if state.get("status") == "PAUSED": return "PAUSED"
    return None


def summary(s):
    state = s.get("PIPELINE_STATE.json") or s.get("BUDGET.json") or {}; hb = s.get("heartbeat.json") or {}
    b = s.get("budget_ledger.json") or s.get("BUDGET.json") or {}
    return dict(experiment_status=state.get("status", "UNKNOWN"),
        progress={k:hb[k] for k in ("stage", "case_key", "episode_step", "episodes_done", "episodes_planned", "updates", "groups_done", "updated_utc") if k in hb},
        budget={k:b[k] for k in ("spent_seconds", "used", "actual_trial_controls", "session_open", "spent_s", "actual") if k in b},
        error=state.get("error") or state.get("reason"), read_errors=s.get("read_errors", []))


def observe(spec):
    out = inside(spec["output"]); out.mkdir(parents=True, exist_ok=True)
    own = dict(pid=os.getpid(), created=psutil.Process().create_time(), run=spec["run"], contract_digest=spec["contract_digest"])
    lock = out / "LOCK.json"
    if (out / "REPORT.json").exists(): return read(out / "REPORT.json")
    try: fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        old = read(lock)
        if alive(old): return dict(observer_status="ALREADY_WATCHING", owner=old, output=str(out), observer_exit_code=0)
        # This is only our observer lock, never an experiment's ownership lock.
        os.replace(lock, out / ("STALE_LOCK_" + uuid.uuid4().hex + ".json"))
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    with os.fdopen(fd, "w", encoding="utf-8") as f: json.dump(own, f)
    started = time.monotonic(); cpu_started = time.process_time(); checks = 0; event = None; last = {}; status = "OBSERVATION_ERROR"; error = None; previous = None
    write(out / "OWNER.json", own)
    try:
        token = spec.get("worker")
        event = ProcessEvent(token) if token else None
        while True:
            checks += 1; last = snapshot(spec)
            if not last["identity_observed"]: raise ValueError("no experiment contract binding observed")
            exited = event is None or event.wait(0)
            done = terminal(last, exited)
            if done: status = done; break
            if exited:
                # A bounded finalizer grace; no repeated model or log polling.
                time.sleep(spec["exit_grace_seconds"])
                checks += 1; last = snapshot(spec)
                status = terminal(last, True) or ("OBSERVATION_ERROR" if last["read_errors"] else "PROCESS_EXITED")
                break
            elapsed = time.monotonic() - started
            if elapsed >= spec["max_observation_seconds"]:
                status = "OBSERVATION_TIMEOUT"; break
            previous = delay(elapsed, spec["expected_seconds"], previous, spec["min_interval_seconds"], spec["max_interval_seconds"], spec["fallback_seconds"])
            wait = min(previous, spec["max_observation_seconds"] - elapsed)
            write(out / "STATUS.json", dict(observer_status="WAITING", updated_utc=utc(), checks=checks,
                next_timer_check_seconds=wait, worker_exit_event_enabled=os.name == "nt", **summary(last)))
            event.wait(wait)
    except ValueError as exc: status = "IDENTITY_MISMATCH"; error = str(exc)
    except Exception as exc: status = "OBSERVATION_ERROR"; error = repr(exc)
    finally:
        code = event.code if event else None
        if event: event.close()
        report = dict(observer_status=status, observer_exit_code=CODES[status], utc=utc(),
            run=spec["run"], contract_digest=spec["contract_digest"], worker=spec.get("worker"),
            worker_exit_code=code, elapsed_observation_seconds=time.monotonic()-started,
            observer_processing_cpu_seconds=time.process_time()-cpu_started,
            snapshot_reads=checks, observer_error=error, **summary(last),
            scope="Read-only observation. COMPLETE means terminal result present, not independent scientific acceptance. No experiment launched, resumed, stopped or changed.")
        write(out / "REPORT.json", report)
        (out / "REPORT.md").write_text("# Experiment observation\n\n" +
            f"Observer outcome: **{status}**. Experiment state: **{report['experiment_status']}**.\n\n" +
            f"Run: `{spec['run']}`\n\nContract: `{spec['contract_digest']}`\n\n" +
            f"Worker: `{spec.get('worker')}`; exit code: `{code}`.\n\n" +
            f"Snapshot reads: {checks}; elapsed observation: {report['elapsed_observation_seconds']:.3f} seconds.\n\n" +
            report["scope"] + "\n\nSee REPORT.json for compact progress, budget, errors and return code.\n", encoding="utf-8")
        if lock.exists() and read(lock) == own: lock.unlink()
    return report


def make_spec(args):
    run = inside(args.run)
    if not run.is_dir(): raise ValueError("explicit existing run required")
    worker = dict(pid=args.pid, created=args.created) if args.pid is not None else None
    if worker is None and (run / "owner.json").exists():
        token = read(run / "owner.json"); worker = dict(pid=int(token["pid"]), created=float(token["created"]))
    if (args.pid is None) != (args.created is None): raise ValueError("PID and creation time must be supplied together")
    numeric = [args.min_interval, args.max_interval, args.fallback, args.max_wait, args.exit_grace]
    if not all(math.isfinite(x) and x > 0 for x in numeric) or args.min_interval > args.max_interval:
        raise ValueError("finite positive observation bounds required")
    if args.expected_seconds is not None and (not math.isfinite(args.expected_seconds) or args.expected_seconds <= 0):
        raise ValueError("ETA must be finite and positive, or omitted for UNKNOWN")
    if not args.contract_digest or len(args.contract_digest) != 64 or any(x not in "0123456789abcdef" for x in args.contract_digest):
        raise ValueError("explicit frozen SHA256 contract digest required")
    key = hashlib.sha256(json.dumps([str(run), args.contract_digest, worker], sort_keys=True).encode()).hexdigest()[:16]
    out = inside(args.output) if args.output else ROOT / ".runtime/research_wait" / (run.name + "_" + key)
    if out == run or run in out.parents: raise ValueError("observation output must be outside the experiment run")
    spec = dict(run=str(run), output=str(out), contract_digest=args.contract_digest, worker=worker,
        expected_seconds=args.expected_seconds, min_interval_seconds=args.min_interval,
        max_interval_seconds=args.max_interval, fallback_seconds=args.fallback,
        max_observation_seconds=args.max_wait, exit_grace_seconds=args.exit_grace,
        observer_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    s = snapshot(spec)
    if not worker and terminal(s, True) is None:
        raise ValueError("no live worker identity: cannot observe an unlaunched/pending/unknown run")
    if not s["identity_observed"]: raise ValueError("explicit contract identity not yet observed")
    return spec


def start(spec):
    out = Path(spec["output"]); out.mkdir(parents=True, exist_ok=True)
    if (out / "REPORT.json").exists(): return read(out / "REPORT.json")
    if (out / "OWNER.json").exists() and alive(read(out / "OWNER.json")):
        return dict(observer_status="ALREADY_WATCHING", owner=read(out / "OWNER.json"), output=str(out), observer_exit_code=0)
    if os.name != "nt": raise ValueError("detached start is currently qualified only on Windows; use watch on other systems")
    request = out / ("REQUEST_" + uuid.uuid4().hex + ".json")
    argv = [sys.executable, "-B", str(Path(__file__).resolve()), "watch", "--spec", str(request)]
    write(request, dict(spec=spec, command_line=subprocess.list2cmdline(argv), project_root=str(ROOT)))
    try:
        process = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
            str(Path(__file__).with_name("detach.ps1")), "-Request", str(request)],
            capture_output=True, text=True, timeout=25, check=True)
    except subprocess.TimeoutExpired:
        return dict(observer_status="DISPATCH_OUTCOME_UNKNOWN", output=str(out), request=str(request), observer_exit_code=0,
            instruction="Inspect the retained request, owner identity and report; a command timeout is not proof that dispatch failed. Do not blindly dispatch again.")
    pid = int(process.stdout.strip().splitlines()[-1])
    # Check only startup acknowledgement for at most five seconds, never the experiment loop.
    deadline = time.monotonic()+5
    while time.monotonic() < deadline:
        if (out / "REPORT.json").exists(): return read(out / "REPORT.json")
        if (out / "OWNER.json").exists():
            owner = read(out / "OWNER.json")
            if alive(owner): return dict(observer_status="DETACHED_OBSERVER_READY", owner=owner, output=str(out), report=str(out/"REPORT.json"), observer_exit_code=0)
        time.sleep(.05)
    return dict(observer_status="DISPATCH_ACKNOWLEDGEMENT_PENDING", pid=pid, output=str(out), request=str(request), observer_exit_code=0,
        instruction="Retain this request and inspect exact PID/files; do not dispatch again solely because acknowledgement is late.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["watch", "start", "status", "wait"])
    p.add_argument("--spec"); p.add_argument("--run"); p.add_argument("--contract-digest")
    p.add_argument("--pid", type=int); p.add_argument("--created", type=float); p.add_argument("--output")
    p.add_argument("--expected-seconds", type=float)
    p.add_argument("--min-interval", type=float, default=300); p.add_argument("--max-interval", type=float, default=3600)
    p.add_argument("--fallback", type=float, default=1800); p.add_argument("--max-wait", type=float, default=86400)
    p.add_argument("--exit-grace", type=float, default=1)
    a = p.parse_args()
    try:
        if a.action in ("status", "wait"):
            out = inside(a.output)
            if a.action == "wait" and not (out/"REPORT.json").exists():
                event = ProcessEvent(read(out/"OWNER.json"))
                try: event.wait(a.max_wait)
                finally: event.close()
            value = read(out/"REPORT.json") if (out/"REPORT.json").exists() else dict(observer_status="WAITING", output=str(out), owner=read(out/"OWNER.json"))
        else:
            spec = read(a.spec)["spec"] if a.spec else make_spec(a)
            inside(spec["run"]); inside(spec["output"])
            value = start(spec) if a.action == "start" else observe(spec)
        print(json.dumps(value, ensure_ascii=False, allow_nan=False))
        return value.get("observer_exit_code", 0)
    except Exception as exc:
        print(json.dumps(dict(observer_status="REQUEST_REJECTED", error=repr(exc)), ensure_ascii=False))
        return 15


if __name__ == "__main__": raise SystemExit(main())
