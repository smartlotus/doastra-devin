"""Single-file cloud bootstrap: short network gate, then unchanged preflight.

Upload the source bundle once and run this script from the notebook terminal.
It creates a fresh run directory, writes complete logs, and stops before any
installation, model, or dataset download when a critical source is unavailable.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

FLOOR = 3 * 1024**3


def _write(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _run(argv: list[str], cwd: Path, log: Path, timeout: float) -> dict:
    started = time.monotonic()
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=(sys.platform == "linux"))
        try:
            code = process.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            if sys.platform == 'linux':
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                process.kill()
            process.wait(timeout=10)
            code = process.returncode
    return {"argv": argv, "returncode": code, "timeout": timed_out,
            "elapsed_seconds": round(time.monotonic() - started, 3), "log": str(log)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--network-config", type=Path, required=True,
                        help='Exact critical artifact URLs and sizes; site indexes alone are not admission')
    args = parser.parse_args()
    root = args.bundle_root.resolve()
    run = args.run.resolve()
    if sys.platform != 'linux':
        raise RuntimeError('Cloud Linux only; no local setup')
    config = json.loads(args.network_config.read_text(encoding='utf-8'))
    if not isinstance(config, list) or not any(s.get('kind') == 'artifact' and s.get('required', True) for s in config):
        raise ValueError('Require critical artifact probes before setup')
    if run.exists():
        raise FileExistsError("run directory already exists; use a new run id")
    if not run.parent.is_dir() or shutil.disk_usage(run.parent).free < FLOOR:
        raise OSError("persistent parent is missing or below the 3 GiB floor")
    run.mkdir()
    record = {"schema": "pi0.amd.bootstrap.v1", "status": "STARTED", "bundle_root": str(root),
              "run": str(run), "created_unix": time.time(), "installs": 0, "artifact_downloads": 0}
    _write(run / "BOOTSTRAP.json", record)

    env_dir = root / "research" / "pi0_modelscope_env_20261028"
    probe = env_dir / "network_probe.py"
    probe_args = [sys.executable, "-B", str(probe), "--output", str(run / "network.json")]
    if args.network_config:
        probe_args += ["--config", str(args.network_config.resolve())]
    record["network"] = _run(probe_args, root, run / "network.log", 90)
    network = json.loads((run / "network.json").read_text(encoding="utf-8")) if (run / "network.json").exists() else {}
    if record["network"]["returncode"] != 0 or network.get("status") != "PASS":
        record.update({"status": "BLOCKED_BEFORE_PREFLIGHT", "reason": "critical network source unavailable"})
        _write(run / "BOOTSTRAP.json", record)
        return 2

    preflight = root / "research" / "pi0_modelscope_amd_20261028" / "prepare.py"
    record["preflight"] = _run([sys.executable, "-B", str(preflight), "--run", str(run / "preflight")],
                               root, run / "preflight.log", 780)
    record["status"] = "SYSTEM_PREFLIGHT_PASS_NOT_PI0" if record["preflight"]["returncode"] == 0 else "SYSTEM_PREFLIGHT_FAILED"
    record['next'] = 'Inspect system evidence; prepare separate cached isolated environment. No automatic install or training.'
    _write(run / "BOOTSTRAP.json", record)
    return 0 if record["preflight"]["returncode"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
