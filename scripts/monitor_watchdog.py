"""Hidden watchdog: whenever a run heartbeat is fresh and no monitor window
is open, open one via Explorer so the console gets proper user-session
handles. Read-only; lives in scripts/ so it never touches the frozen code
fingerprint. Single-instance by pid file; safe to start repeatedly."""
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PIDFILE = ROOT / ".runtime" / "monitor_watchdog.pid"
LOG = ROOT / ".runtime" / "monitor_watchdog.log"
BAT = ROOT / "启动监控.bat"
FRESH_HEARTBEAT = 120   # seconds; project counts as running within this window
SPAWN_COOLDOWN = 60     # seconds between spawn attempts (bat startup latency)


def log(msg):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


def project_running():
    if (ROOT / ".runtime" / "campaign.lock").exists():
        return True
    now = time.time()
    for hb in (ROOT / "runs").glob("*/heartbeat.json"):
        try:
            if now - hb.stat().st_mtime < FRESH_HEARTBEAT:
                return True
        except OSError:
            pass
    return False


def monitor_running():
    import psutil
    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            if p.info["pid"] == me:
                continue
            cl = " ".join(p.info["cmdline"] or [])
            if "live_monitor.py" in cl and "bash" not in cl:
                return True
        except Exception:
            pass
    return False


def main():
    PIDFILE.parent.mkdir(exist_ok=True)
    if PIDFILE.exists():
        try:
            import psutil
            old = int(PIDFILE.read_text())
            psutil.Process(old)
            log("already running as %d; exit" % old)
            return
        except Exception:
            pass  # stale pid file
    PIDFILE.write_text(str(os.getpid()))
    log("watchdog start pid=%d" % os.getpid())
    last_spawn = 0.0
    try:
        while True:
            try:
                if (project_running() and not monitor_running()
                        and time.time() - last_spawn > SPAWN_COOLDOWN):
                    subprocess.Popen(["explorer.exe", str(BAT)])
                    last_spawn = time.time()
                    log("monitor spawn requested via explorer")
            except Exception as e:
                log("error: %r" % e)
            time.sleep(5)
    finally:
        PIDFILE.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
