"""Auto-continuation pipeline for the deployment-direction plan.

Wait for the G04 quality worker to exit, produce the G04 gate report, and
follow the plan's decision tree without further interaction:

- FEWSTEP_GATE_PASS: run the pre-frozen G06-CONFIRM-V1 round (fresh resets,
  single few-step config, absolute screen) through prefix/latency/quality,
  write the confirmation report, generate the G07 delivery package
  (MODEL_CARD + deployment manifest), and commit the evidence.
- FEWSTEP_GATE_MISS: stop and record the miss; the G05 distillation branch
  needs its own admission contract and is not auto-started here.

Every dispatched step is bounded by an authorization object bound to the
protocol digest (the user's standing instruction to continue the plan flow is
recorded verbatim in authorized_by_user).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PRODUCTION_PYTHON = Path(
    r'C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe')
G04_RUN = ROOT / 'runs/g04_fewstep_0ac82c69f90a'
G04_PROTOCOL = ROOT / 'reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V1.json'
G06_PROTOCOL = ROOT / 'reports/deployment_direction_20261002/rev_005/G06_CONFIRM_V1.json'
LOG = ROOT / '.runtime/tmp/continue_pipeline.log'


def log(message):
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as stream:
        stream.write(line + '\n')


def worker_running(pattern):
    script = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
              "ForEach-Object { \"{0}|{1}\" -f $_.ProcessId, $_.CommandLine }")
    out = subprocess.run(['powershell', '-NoProfile', '-Command', script],
                         capture_output=True, text=True, timeout=30)
    return any(pattern in line for line in out.stdout.splitlines())


def run(cmd, env=None, timeout=7200):
    merged = dict(os.environ)
    if env:
        merged.update(env)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          timeout=timeout, encoding='utf-8', errors='replace', env=merged)
    log(f"cmd rc={proc.returncode}: {' '.join(str(c) for c in cmd[:6])}...")
    if proc.returncode != 0:
        log(f"stderr tail: {(proc.stderr or '')[-600:]}")
    return proc.returncode, proc.stdout, proc.stderr


def wait_for_g04_exit(timeout_hours=12):
    deadline = time.time() + timeout_hours * 3600
    while time.time() < deadline:
        if not worker_running('g04_runner.py quality'):
            log('G04 quality worker has exited')
            return True
        time.sleep(120)
    log('timeout waiting for G04 worker')
    return False


def freeze_g06_authorization():
    sys.path.insert(0, str(ROOT))
    from research.deployment_efficiency import protocol as protocol_mod
    doc = protocol_mod.load_protocol(G06_PROTOCOL)
    digest = protocol_mod.protocol_digest(doc)
    run_root = ROOT / f'runs/g06_confirm_{digest[:12]}'
    run_root.mkdir(parents=True, exist_ok=True)
    auth = {'schema': 'deployment-efficiency-authorization-v1',
            'execution_enabled': True,
            'authorized_by_user': '用户 2026-10-03 指令：准备好 G04 结束后直接自动续跑'
                                  '（continue_pipeline 按 G06-CONFIRM-V1 执行确认轮与交付）',
            'authorized_actions': ['engineering-prefix', 'benchmark-latency',
                                   'evaluate-fixed-models'],
            'protocol_digest': digest,
            'cap_hours': 3.0,
            'granted_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'scope': 'G06 confirmation round only: prefix, latency, 125 closed-loop '
                     'episodes of the frozen few-step serving config, report; no '
                     'training, no distillation, no robot hardware'}
    (run_root / 'authorization.json').write_text(
        json.dumps(auth, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    from research.deployment_efficiency import execution
    for action in auth['authorized_actions']:
        execution.check_authorization(auth, action=action, protocol_digest=digest,
                                      run_root=run_root)
    log(f'G06 authorization frozen at {run_root}')
    return run_root, digest


def main():
    log('continue pipeline started')
    if not wait_for_g04_exit():
        return 4
    time.sleep(30)  # let the last receipt flush
    rc, out, _err = run([sys.executable, '-m',
                         'research.deployment_efficiency.g04_report',
                         '--run', str(G04_RUN)])
    if rc != 0:
        log('g04_report failed; stopping')
        return 4
    gate = json.loads((ROOT / 'reports/deployment_direction_20261002/rev_005/'
                       'G04_GATE_REPORT.json').read_text(encoding='utf-8-sig'))
    verdict = gate['gate_result']['verdict']
    log(f'G04 gate verdict: {verdict}')
    if verdict != 'FEWSTEP_GATE_PASS':
        log('gate missed: the G05 distillation branch needs its own admission '
            'contract; not auto-started. Stopping with evidence preserved.')
        return 4

    g06_run, g06_digest = freeze_g06_authorization()
    env = {'G04_PROTOCOL_PATH': str(G06_PROTOCOL)}
    rc, _out, _err = run([str(PRODUCTION_PYTHON), '-B',
                          'research/deployment_efficiency/g04_runner.py',
                          'prefix', '--run', str(g06_run)], env=env, timeout=3600)
    if rc != 0:
        log('G06 prefix failed; stopping')
        return 4
    rc, _out, _err = run([str(PRODUCTION_PYTHON), '-B',
                          'research/deployment_efficiency/g04_runner.py',
                          'latency', '--run', str(g06_run)], env=env, timeout=3600)
    if rc != 0:
        log('G06 latency failed; stopping')
        return 4
    rc, _out, _err = run([str(PRODUCTION_PYTHON), '-B',
                          'research/deployment_efficiency/g04_runner.py',
                          'quality', '--run', str(g06_run)], env=env, timeout=14400)
    if rc != 0:
        log('G06 quality failed; stopping')
        return 4
    rc, _out, _err = run([sys.executable, '-m',
                          'research.deployment_efficiency.g06_report',
                          '--run', str(g06_run)])
    if rc != 0:
        log('g06 report failed; stopping')
        return 4
    g06_report_path = (ROOT / 'reports/deployment_direction_20261002/rev_005/'
                       'G06_CONFIRM_REPORT.json')
    rc, _out, _err = run([sys.executable, '-m',
                          'research.deployment_efficiency.g07_delivery',
                          '--g04-report',
                          str(ROOT / 'reports/deployment_direction_20261002/rev_005/'
                              'G04_GATE_REPORT.json'),
                          '--g06-report', str(g06_report_path)])
    if rc != 0:
        log('g07 delivery failed; stopping')
        return 4
    run(['git', 'add', 'reports/deployment_direction_20261002/rev_005',
         'reports/deployment_direction_20261002/rev_006_delivery',
         str(g06_run)])
    run(['git', 'commit', '-m',
         f'G06 confirmation + G07 delivery package for the few-step serving config '
         f'(digest {g06_digest[:12]})'])
    run(['git', 'push', 'origin', 'codex/manipulation-sampling-execution'])
    log('pipeline complete: G06 confirmation + G07 delivery committed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
