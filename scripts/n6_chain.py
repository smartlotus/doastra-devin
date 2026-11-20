"""Chain the prepared stages: wait for one to finish cleanly, then start the next.

The registered stages are N6D (high-power Diffusion) -> N6E (equal-n ACT anchor) -> N6F
(training-budget control) -> N7 (ACT anchor on the N6D reset window) -> N8-A (schedule isolation)
-> N8-B 1000u -> N8-B 4000u (replication of both training lengths). Each hand-off is gated on
the committed state of the finished stage, and the next stage is started through the same
`--start-detached` path a human uses, so ProjectLock, identity drift, budget feasibility,
seed-window audit, disk space and the STOP marker are still enforced by the runners themselves.
This script writes no campaign state and decides nothing the runners have not already decided; it
is a driver, not a second scheduler (docs/OPS_PIPELINE_PROFILE.md).

It launches the runner directly rather than through scripts/run.ps1 on purpose: run.ps1 is inside
`code_fingerprint`, so adding a branch there while a formal run is live would drift that run's
registered identity. The environment isolation is copied from scripts/write_bat_launchers.py and
tests/test_n6_chain.py fails if the two ever disagree.

Safety properties that are deliberate:
  - the stage already running is never restarted or interrupted;
  - a stage is considered done only when every registered node is done AND, for evaluation nodes,
    the gate is PASS with the full episode count. A pause, failure, short cell, stale heartbeat or
    busy GPU stops the chain instead of papering over it;
  - a refusal that can clear by itself (a GPU still draining, a lock released a second later) is
    retried a bounded number of times, because a hand-off that dies on a one-second race is worse
    than one that waits;
  - every stage that may be started must be named in --confirm, so an accidental invocation cannot
    launch a formal run;
  - it does not survive a reboot. The re-entry command is printed and appended to the receipt.

Usage:
    python -B scripts/n6_chain.py --detach --sequence n6f,n7 --confirm n7
    python -B scripts/n6_chain.py --dry-run --sequence n6f,n7 --confirm n7
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from spatial.core import inside, read_json
import n6b_diffusion_eval as act_runner
import n6c_batched_eval as diffusion_runner
import n6f_train_eval as budget_runner
import n6c_monitor as mon
from write_bat_launchers import INTERPRETER

# key -> what a human would type to start it, and how to read its progress.
STAGES = {
    'n6d': {'run': 'runs/n6d_highpower_b10', 'config': 'configs/n6d_highpower.json',
            'script': 'n6c_batched_eval.py', 'validator': diffusion_runner.validate},
    'n6e': {'run': 'runs/n6e_highpower_b11', 'config': 'configs/n6e_highpower.json',
            'script': 'n6b_diffusion_eval.py', 'validator': act_runner.validate},
    'n6f': {'run': 'runs/n6f_d4000_b10', 'config': 'configs/n6f_d4000.json',
            'script': 'n6f_train_eval.py', 'validator': budget_runner.validate},
    'n7': {'run': 'runs/n7_act_paired', 'config': 'configs/n7_act_paired.json',
           'script': 'n6b_diffusion_eval.py', 'validator': act_runner.validate},
    # N8 is one question with two arms, so it registers as three stages: N8-A isolates the cosine
    # schedule at the baseline update count, and the two N8-B runs are the two training lengths of
    # the same four new optimizer seeds. They are a sequence because the 1000u and 4000u cells are
    # paired seed by seed -- only the second one makes the first interpretable.
    'n8a': {'run': 'runs/n8a_schedule_isolated_b10', 'config': 'configs/n8a_schedule_isolated.json',
            'script': 'n6f_train_eval.py', 'validator': budget_runner.validate},
    'n8b1000': {'run': 'runs/n8b_replicate_1000u_b10',
                'config': 'configs/n8b_replicate_1000u.json',
                'script': 'n6f_train_eval.py', 'validator': budget_runner.validate},
    'n8b4000': {'run': 'runs/n8b_replicate_4000u_b10',
                'config': 'configs/n8b_replicate_4000u.json',
                'script': 'n6f_train_eval.py', 'validator': budget_runner.validate},

}
RECEIPT = ROOT / '.runtime/n6_chain.log'

# Mirrors COMMON + ISOLATION in scripts/write_bat_launchers.py, which is what the double-click
# wrappers set before calling the same runner. Kept here so a chained start is identical to a
# manual one, and asserted against that file by tests/test_n6_chain.py.
RUNTIME_ENV = {
    'PYTHONDONTWRITEBYTECODE': '1',
    'PYTHONNOUSERSITE': '1',
    'PYTHONUTF8': '1',
    'PYTHONPATH': str(ROOT / 'src'),
    'HF_HUB_OFFLINE': '1',
    'HF_DATASETS_OFFLINE': '1',
    'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
    'HF_HOME': str(ROOT / '.runtime/cache/hf'),
    'HF_HUB_CACHE': str(ROOT / '.runtime/cache/hf/hub'),
    'HF_DATASETS_CACHE': str(ROOT / '.runtime/cache/datasets'),
    'TORCH_HOME': str(ROOT / '.runtime/cache/torch'),
    'TORCH_EXTENSIONS_DIR': str(ROOT / '.runtime/torch_extensions'),
    'MPLCONFIGDIR': str(ROOT / '.runtime/matplotlib'),
    'XDG_CACHE_HOME': str(ROOT / '.runtime/cache'),
    'TEMP': str(ROOT / '.runtime/tmp'),
    'TMP': str(ROOT / '.runtime/tmp'),
    'TMPDIR': str(ROOT / '.runtime/tmp'),
    'CUDA_CACHE_PATH': str(ROOT / '.runtime/cuda'),
    'NUMBA_CACHE_DIR': str(ROOT / '.runtime/numba'),
}
RUNTIME_MKDIR = ('HF_HOME', 'TEMP')


def stage_environment() -> dict:
    env = dict(os.environ)
    env.update(RUNTIME_ENV)
    for key in RUNTIME_MKDIR:
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def stage_command(key) -> list[str]:
    """The exact command the double-click wrapper runs, interpreter included.

    The project interpreter is not the one that happens to be running this script. On this box only
    the lerobot virtualenv can import lerobot, so a chain started from another interpreter launches a
    coordinator that dies on the first import - which is what killed the first N7 start while its
    wrapper looked healthy.
    """
    stage = STAGES[key]
    if not Path(INTERPRETER).is_file():
        raise SystemExit(f'project interpreter missing: {INTERPRETER}')
    return [INTERPRETER, '-u', '-B', str(ROOT / 'scripts' / stage['script']), '--start-detached',
            '--config', str(ROOT / stage['config']), '--run', str(ROOT / stage['run'])]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def receipt(line):
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    with open(RECEIPT, 'a', encoding='utf-8') as handle:
        handle.write(json.dumps({'at': now(), 'line': line}, ensure_ascii=False) + '\n')
    print(f'{datetime.datetime.now():%H:%M:%S} {line}', flush=True)


def stage_run(key):
    return ROOT / STAGES[key]['run']


def node_entry(run, node, config):
    """Committed state of one registered node, for evaluation as well as training nodes."""
    node_id = node['id']
    if node.get('kind') == 'train':
        terminal = mon.read(run / node_id / 'terminal.json')
        complete = mon.node_done_train(terminal, node)
        return {'id': node_id, 'verdict': 'PASS' if complete else None,
                'observed': int(terminal.get('updates', terminal.get('total_updates', 0))),
                'expected': int(node.get('updates', 0)), 'kind': 'train'}
    gate = mon.read(run / node_id / 'gate.json')
    return {'id': node_id, 'verdict': gate.get('verdict'), 'observed': int(gate.get('observed', 0)),
            'expected': int(gate.get('expected', config['eval_count'])), 'kind': 'eval'}


def node_report(run):
    """Committed state of a whole stage: status, per-node verdict, and how stale the heartbeat is."""
    manifest = mon.read(run / 'manifest.json')
    if not manifest:
        return {'known': False, 'nodes': [], 'status': 'MISSING', 'node': ''}
    config = manifest['config']
    nodes = [node_entry(run, node, config) for node in manifest.get('plan', [])]
    heartbeat = mon.read(run / 'heartbeat.json')
    terminal = mon.read(run / 'terminal.json')
    status = terminal.get('status') or heartbeat.get('status') or 'UNKNOWN'
    age = None
    if heartbeat.get('updated'):
        try:
            stamp = datetime.datetime.fromisoformat(heartbeat['updated'])
            age = (datetime.datetime.now(datetime.timezone.utc) - stamp).total_seconds()
        except ValueError:
            age = None
    return {'known': True, 'status': status, 'nodes': nodes, 'heartbeat_age_s': age,
            'node': heartbeat.get('node', ''),
            'episodes': sum(n['observed'] for n in nodes if n['kind'] == 'eval'),
            'episodes_expected': sum(n['expected'] for n in nodes if n['kind'] == 'eval')}


def handoff_decision(report, stop_present, stale_limit=900, authorize=True):
    """(action, reason) where action is wait | done | launch | refuse.

    'done' means this stage is finished and clean, so the sequence may advance. It is deliberately
    not 'launch': a finished stage must never be started again by the chain, and conflating the two
    made the driver relaunch its own completed first stage once per poll. 'launch' means this stage
    has not been started and is authorised to be started.

    `authorize` is False for the stage the operator is already running: that one may only ever be
    waited on, never restarted by this script.
    """
    if not report['known']:
        return ('launch', 'the stage has not been started yet') if authorize else (
            'refuse', 'the stage has no manifest and is not authorised to be started here')
    if stop_present:
        return 'refuse', 'STOP marker present; a human paused this campaign'
    complete = [n for n in report['nodes'] if n['verdict'] == 'PASS']
    if report['status'] == 'COMPLETE':
        if len(complete) != len(report['nodes']):
            missing = [n['id'] for n in report['nodes'] if n['verdict'] != 'PASS']
            return 'refuse', f'COMPLETE but these nodes have no PASS gate: {missing}'
        short = [n['id'] for n in report['nodes'] if n['observed'] != n['expected']]
        if short:
            return 'refuse', f'PASS gates do not carry the full cell: {short}'
        return 'done', f"all {len(complete)} nodes PASS at {report['episodes']} episodes"
    if report['status'] in ('FAILED', 'TOTAL_BUDGET', 'NODE_BUDGET', 'PAUSED', 'INCOMPLETE'):
        return 'refuse', f'run ended {report["status"]} at node {report["node"] or "-"}'
    age = report.get('heartbeat_age_s')
    if age is not None and age > stale_limit:
        return 'refuse', (f'heartbeat is {age / 60:.0f} min old while status is '
                          f'{report["status"]}; the coordinator is gone, inspect before chaining')
    return 'wait', (f"{report['status']} node={report['node'] or '-'} "
                    f"episodes={report['episodes']}/{report['episodes_expected']} "
                    f"gates={len(complete)}/{len(report['nodes'])}")


def gpu_busy():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        util, mem = [int(x.strip()) for x in out.stdout.strip().split(',')]
        return mem > 512 or util > 20, f'{util}% {mem}MiB'
    except Exception:
        return False, 'unknown'


def launch_stage(key, dry=False):
    """Start one stage the way the double-click wrapper does, or explain why it will not start now.

    Returns {'ok', 'retry', 'detail'}. `retry` marks a refusal that can clear on its own: the
    previous stage's GPU memory draining, its project lock released a moment later, or free disk
    still moving. A hand-off that gives up on the first such race leaves the operator with a half
    finished campaign at three in the morning, so the driver waits instead.
    """
    stage = STAGES[key]
    try:
        config = read_json(ROOT / stage['config'])
        stage['validator'](config)
    except Exception as exc:
        return {'ok': False, 'retry': False, 'detail': f'refused: {stage["config"]} is rejected: {exc}'}
    command = stage_command(key)
    free = shutil.disk_usage(ROOT).free / 2 ** 30
    if free < config['min_free_gib']:
        return {'ok': False, 'retry': True,
                'detail': f'refused: disk {free:.1f} GiB below the registered '
                          f'{config["min_free_gib"]} GiB'}
    busy, detail = gpu_busy()
    if busy:
        return {'ok': False, 'retry': True, 'detail': f'refused: GPU still busy ({detail}); '
                                                     'the campaign is serial by design'}
    if dry:
        return {'ok': True, 'retry': False, 'detail': 'would launch ' + key + ': ' + ' '.join(command[3:])}
    try:
        proc = subprocess.run(command, cwd=ROOT, env=stage_environment(), capture_output=True,
                              text=True, timeout=1800)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {'ok': False, 'retry': True, 'detail': f'{command[3]} start attempt failed: {exc}'}
    reported = [line for line in (proc.stdout + proc.stderr).splitlines() if line.strip()]
    outcome = f'{Path(command[3]).name} exit {proc.returncode}: ' + ' | '.join(reported[-3:])
    if proc.returncode != 0:
        return {'ok': False, 'retry': True, 'detail': outcome}
    return {'ok': True, 'retry': False, 'detail': outcome}


def wait_for_stage(key, poll, stale_limit, authorize, attempts=8, retry_seconds=180.):
    """Block until this stage is done; start it first when the sequence authorises a cold start.

    A stage may be cold-started at most once by this process: if the launch does not lead to
    progress, the chain stops rather than relaunching on every poll. Transient refusals inside that
    single authorised start are retried up to `attempts` times.
    """
    run = stage_run(key)
    started = False
    while True:
        report = node_report(run)
        action, reason = handoff_decision(report, (ROOT / 'STOP').exists(), stale_limit,
                                          authorize and not started)
        if action == 'wait':
            time.sleep(poll)
            continue
        if action == 'done':
            receipt(f'{key}: complete - {reason}')
            return True
        if action == 'refuse':
            receipt(f'{key}: stopped - {reason}')
            return False
        receipt(f'{key}: starting - {reason}')
        started = True
        for attempt in range(1, attempts + 1):
            outcome = launch_stage(key)
            receipt(f'{key}: attempt {attempt}/{attempts} - {outcome["detail"]}')
            if outcome['ok']:
                break
            if outcome['retry'] and attempt < attempts:
                receipt(f'{key}: waiting out a transient refusal, retrying in {retry_seconds:.0f} s')
                time.sleep(retry_seconds)
                continue
            receipt(f'{key}: giving up on {key}')
            return False
        time.sleep(poll)


def main():
    ap = argparse.ArgumentParser(description='Run the prepared group-b stages back to back')
    ap.add_argument('--sequence', default='n6d,n6e,n6f,n7,n8a,n8b1000,n8b4000',
                    help=f'comma-separated stages, known: {",".join(STAGES)}')
    ap.add_argument('--poll', type=float, default=60.)
    ap.add_argument('--stale-limit', type=float, default=1800.)
    ap.add_argument('--confirm', default='',
                    help='comma-separated stages this run is authorised to start')
    ap.add_argument('--dry-run', action='store_true', help='report decisions, never launch')
    ap.add_argument('--detach', action='store_true', help='re-run this script with no console')
    ap.add_argument('--launch-attempts', type=int, default=8,
                    help='how many times to retry a start that a transient guard refused')
    ap.add_argument('--launch-retry', type=float, default=180.,
                    help='seconds between retries of a transiently refused start')
    args = ap.parse_args()

    sequence = [key.strip() for key in args.sequence.split(',') if key.strip()]
    unknown = [key for key in sequence if key not in STAGES]
    if unknown:
        sys.exit(f'unknown stages: {unknown}; known: {sorted(STAGES)}')
    authorised = {key.strip() for key in args.confirm.split(',') if key.strip()}
    chained = sequence[1:]

    if args.detach:
        logs = ROOT / '.runtime'
        logs.mkdir(exist_ok=True)
        stamp = int(time.time())
        command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                   '--sequence', args.sequence, '--poll', str(args.poll),
                   '--stale-limit', str(args.stale_limit), '--confirm', args.confirm,
                   '--launch-attempts', str(args.launch_attempts),
                   '--launch-retry', str(args.launch_retry)]
        if args.dry_run:
            command.append('--dry-run')
        with open(logs / f'n6_chain_{stamp}.log', 'ab') as log:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=log,
                                     creationflags=0x00000008 | 0x00000200 if os.name == 'nt' else 0)
        print(f'Chain pid {child.pid}, log .runtime/n6_chain_{stamp}.log')
        return

    if args.dry_run:
        print(json.dumps({'sequence': sequence, 'authorised': sorted(authorised),
                          'decisions': [dict(stage=key, **dict(zip(
                              ('action', 'reason'),
                              handoff_decision(node_report(stage_run(key)),
                                               (ROOT / 'STOP').exists(), args.stale_limit,
                                               key in authorised))))
                              for key in sequence],
                          'then': [launch_stage(key, True)['detail'] for key in chained
                                   if key in authorised],
                          'launched': False}, indent=2, default=str))
        return

    if not authorised >= set(chained):
        sys.exit(f'refusing: --confirm must name every stage the chain may start; '
                 f'chained={chained} confirmed={sorted(authorised)}')

    receipt(f'chain armed: {" -> ".join(sequence)}; re-entry: python -B '
            f'scripts/n6_chain.py --sequence {args.sequence} --confirm {args.confirm}')
    for index, key in enumerate(sequence):
        if wait_for_stage(key, args.poll, args.stale_limit, authorize=index > 0,
                          attempts=args.launch_attempts, retry_seconds=args.launch_retry):
            continue
        sys.exit(1)
    receipt('sequence complete')


if __name__ == "__main__":
    main()
