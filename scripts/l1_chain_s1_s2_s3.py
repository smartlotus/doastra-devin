"""L1 chain supervisor: carry S1 (PushT RC0 replication) through S2 and S3 unattended.

The plan makes each stage a separate protocol with its own authorization marker, budget cap and
gate.  This module does not implement any science: it waits for a stage's own terminal artifact,
reads the verdict the stage produced, and only then dispatches the next stage's own driver behind
its own marker.  Every step is defined as data in ``CHAIN_STEPS.json`` so the wiring can be
corrected without touching running code.

Guardrails, in order of how much they cost to violate:
* a STOP file at the project root aborts before every child launch and ends the chain;
* a stage that halts, blocks, or fails to produce its terminal artifact stops the chain loudly --
  the supervisor never substitutes its own guess for a missing verdict;
* GPU serialisation is asserted by machine state (no resident CUDA process), not by a timer;
* the chain records its own authority per stage, so one stage's marker cannot dispatch another.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAIN_DIR = ROOT / 'reports' / 'l1_s1_s2_s3_chain_20261001'
STEPS_PATH = CHAIN_DIR / 'CHAIN_STEPS.json'
STATE_PATH = CHAIN_DIR / 'CHAIN_STATE.json'
LOG_PATH = CHAIN_DIR / 'CHAIN_LOG.txt'
POLL_SECONDS = 300
SCHEMA = 'l1-s1-s2-s3-chain-v1'


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
                   encoding='utf-8')
    os.replace(tmp, path)


def log(line):
    CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open('a', encoding='utf-8') as sink:
        sink.write(f'{now_utc()} {line}\n')


def stop_present():
    return (ROOT / 'STOP').exists() or (ROOT / 'STOP.txt').exists()


def gpu_idle():
    """True when nothing resident owns the CUDA context.

    A query failure is treated as busy: the chain must wait rather than collide with S1.
    """
    try:
        out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                              '--format=csv,noheader'], capture_output=True, text=True, timeout=30)
    except Exception as exc:                                   # noqa: BLE001
        return False, f'nvidia-smi failed: {exc}'
    if out.returncode != 0:
        return False, f'nvidia-smi rc={out.returncode}: {out.stderr.strip()[:200]}'
    rows = [row.strip() for row in out.stdout.splitlines() if row.strip()]
    if rows:
        return False, 'resident compute processes: ' + '; '.join(rows[:6])
    return True, 'no resident compute process'


def field(payload, dotted):
    cursor = payload
    for part in dotted.split('.'):
        if not isinstance(cursor, dict) or part not in cursor:
            return None
        cursor = cursor[part]
    return cursor


def satisfied(step):
    """A step is already done when its terminal artifact exists and matches, if required."""
    gate = step.get('done_when')
    if not gate:
        return False
    path = ROOT / gate['path']
    if not path.is_file():
        return False
    if 'json_field' not in gate:
        return True
    if path.suffix == '.json':
        try:
            value = field(read_json(path), gate['json_field'])
        except Exception:                                        # noqa: BLE001
            return False
        expected = gate.get('equals')
        if expected is None:
            return value is not None
        if isinstance(expected, list):
            return value in expected
        return value == expected
    return True


def processes_matching(needles):
    """Command lines of live processes containing any needle (empty list on query failure).

    Used to refuse a stage hand-off while the previous stage's driver is still alive: an idle GPU
    between two cells is not a free GPU.
    """
    try:
        out = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | "
             "ForEach-Object { '{0}|{1}' -f $_.ProcessId, $_.CommandLine }"],
            capture_output=True, text=True, timeout=60)
    except Exception:                                            # noqa: BLE001
        return []
    hits = []
    for line in (out.stdout or '').splitlines():
        if any(needle in line for needle in needles):
            hits.append(line.strip()[:200])
    return hits


def record(step, status, detail):
    state = read_json(STATE_PATH) if STATE_PATH.is_file() else {'schema': SCHEMA, 'steps': {}}
    state['schema'] = SCHEMA
    state.setdefault('steps', {})[step['id']] = {'status': status, 'detail': detail,
                                                 'recorded_utc': now_utc()}
    state['updated_utc'] = now_utc()
    write_json(STATE_PATH, state)
    log(f'{step["id"]}: {status} :: {str(detail)[:400]}')
    return state


def launch(step):
    cmd = [sys.executable, '-B'] + [str(ROOT / part) if part.endswith('.py') else part
                                    for part in step['argv']]
    env = dict(os.environ)
    env.update(step.get('env', {}))
    cwd = step.get('cwd')
    try:
        out = subprocess.run(cmd, cwd=str(ROOT / cwd) if cwd else str(ROOT), capture_output=True,
                             text=True, env=env, timeout=step.get('timeout_seconds', 6 * 3600))
    except subprocess.TimeoutExpired as exc:
        # A hung child must end as a recorded halt, not as a traceback that kills the supervisor
        # at three in the morning with nobody watching.
        tail = f'TIMEOUT after {exc.timeout} s launching {step["id"]}'
        partial = exc.stdout or exc.stderr or b''
        if isinstance(partial, bytes):
            partial = partial.decode('utf-8', errors='replace')
        return 124, f'{tail}\n{partial[-2000:]}'
    tail = (out.stdout or '')[-4000:] + (('\nSTDERR\n' + out.stderr[-2000:]) if out.stderr else '')
    return out.returncode, tail


def run_chain(steps, *, once=False):
    for step in steps:
        if stop_present():
            record({'id': 'chain', 'argv': [], 'done_when': None}, 'ABORTED_STOP',
                   'a STOP file is present at the project root; the chain will not launch anything')
            return 'ABORTED_STOP'
        if satisfied(step):
            artifact = ROOT / step['done_when']['path'] if step.get('done_when') else None
            verdict = None
            if artifact and artifact.suffix == '.json':
                try:
                    verdict = field(read_json(artifact), step['done_when'].get('json_field', ''))
                except Exception:                                # noqa: BLE001
                    verdict = None
            record(step, 'ALREADY_DONE', {'artifact': str(artifact.relative_to(ROOT)) if artifact
                                          else None, 'value': verdict})
            continue
        if step.get('park_if_absent'):
            # a human asked to start the next stage by hand: stopping is a terminal outcome here,
            # so the loop ends, the final report is written, and nothing is dispatched behind them
            path = ROOT / step['park_if_absent']
            if not path.is_file():
                record(step, step.get('park_status', 'PARKED_AWAITING_MANUAL_RELEASE'),
                       f'waiting for the manual release marker {step["park_if_absent"]}; the chain '
                       'will not dispatch the next stage on its own')
                return step.get('park_status', 'PARKED_AWAITING_MANUAL_RELEASE')

        if step.get('poll_for_artifact'):
            path = ROOT / step['poll_for_artifact']
            if not path.is_file():
                needles = step.get('predecessor_needles') or []
                alive = processes_matching(needles) if needles else []
                if needles and not alive and not stop_present():
                    # silent waiting is the worst outcome: the predecessor died, wrote no verdict,
                    # and nobody asked it to stop.  Say so and end instead of polling forever.
                    record(step, 'TERMINATED_WITHOUT_VERDICT',
                           f'no {path.name} and no living predecessor process '
                           f'({", ".join(needles)}), while no STOP marker is set')
                    return 'TERMINATED_WITHOUT_VERDICT'
                record(step, 'WAITING_PREDECESSOR',
                       f'{path.name} not present yet' +
                       (f'; predecessor alive: {len(alive)} process(es)' if needles else ''))
                return 'WAITING_PREDECESSOR'
            if path.suffix == '.json' and step.get('poll_for_field'):
                try:
                    value = field(read_json(path), step['poll_for_field'])
                except Exception:                                # noqa: BLE001
                    value = None
                if value is None or (step.get('poll_for_equals') is not None
                                     and value not in step['poll_for_equals']):
                    needles = step.get('predecessor_needles') or []
                    alive = processes_matching(needles) if needles else []
                    if needles and not alive and not stop_present():
                        record(step, 'TERMINATED_WITHOUT_ADMISSIBLE_VERDICT',
                               f'{path.name} says {value!r}, which the whitelist rejects, and no '
                               f'predecessor process remains to fix it')
                        return 'TERMINATED_WITHOUT_ADMISSIBLE_VERDICT'
                    record(step, 'WAITING_PREDECESSOR',
                           f'{path.name} {step["poll_for_field"]}={value!r} is not an admissible '
                           f'terminal value for this chain')
                    return 'WAITING_PREDECESSOR'

        gate = step.get('requires_admitted')
        if gate:
            path = ROOT / gate['path']
            value = field(read_json(path), gate['json_field']) if path.is_file() else None
            if value not in gate['equals']:
                record(step, gate.get('record_status', 'TERMINAL_NOT_ADMITTED'),
                       f'{gate["path"]}:{gate["json_field"]}={value!r} is not one of '
                       f'{gate["equals"]}; the stage stops at its own gate instead of spending '
                       'the budget')
                return gate.get('record_status', 'TERMINAL_NOT_ADMITTED')

        for needle in step.get('block_while_running', []):
            hits = processes_matching([needle]) if isinstance(needle, str) else []
            if hits:
                record(step, 'WAITING_PREDECESSOR',
                       f'the previous stage is still alive ({len(hits)} process(es)); '
                       'the chain will not overlap heavy jobs')
                return 'WAITING_PREDECESSOR'

        if not step.get('argv'):
            record(step, 'PREDECESSOR_OK', f'wait-only step satisfied by {step["poll_for_artifact"]}')
            continue
        if not (ROOT / step['argv'][0]).is_file():
            record(step, 'BLOCKED_MISSING_IMPLEMENTATION',
                   f'no driver at {step["argv"][0]}; the chain stops rather than improvising')
            return 'BLOCKED_MISSING_IMPLEMENTATION'

        if step.get('requires_idle_gpu'):
            idle, why = gpu_idle()
            if not idle:
                record(step, 'WAITING_GPU', why)
                return 'WAITING_GPU'

        attempt, skipped_terminal = 0, False
        while True:
            code, tail = launch(step)
            record(step, 'LAUNCHED_RC%d_ATTEMPT%d' % (code, attempt + 1), tail)
            if code == 0:
                break
            policy = step.get('retry') or {}
            transient = (code in (policy.get('rc') or [])
                         and any(marker in tail for marker in (policy.get('contains') or [])))
            if not transient:
                if code in (step.get('continue_on_rc') or []):
                    # a stage can end in its own terminal technical state without forfeiting the
                    # next stage, which carries its own admission and machine gates
                    record(step, 'TERMINAL_RC%d_CHAIN_CONTINUES' % code, tail)
                    skipped_terminal = True
                    break
                terminal = step.get('terminal_rc') or {}
                if code in (terminal.get('rc') or []):
                    # a refusal the research plan itself defines as an end state (insufficient pair
                    # material, a difference review that classifies the candidate as baseline) must
                    # be reported as that verdict, not as a broken chain
                    status = terminal.get('status', 'TERMINAL_AT_%s' % step['id'])
                    record(step, status, tail)
                    return status
                return f'HALTED_AT_{step["id"]}'
            attempt += 1
            if stop_present():
                record(step, 'ABORTED_STOP', 'STOP appeared while waiting to retry')
                return 'ABORTED_STOP'
            if attempt >= int(policy.get('max_attempts', 1)):
                return f'HALTED_RETRY_EXHAUSTED_{step["id"]}'
            log(f'{step["id"]}: transient block ({code}), attempt {attempt} of '
                f'{policy.get("max_attempts")}, waiting {policy.get("wait_seconds")} s')
            time.sleep(float(policy.get('wait_seconds', 600)))
        if skipped_terminal:
            continue
        if step.get('done_when') and not satisfied(step):
            if step.get('tolerate_incomplete'):
                record(step, 'INCOMPLETE_RECORDED', 'driver exited 0 without the terminal artifact')
                continue
            return f'HALTED_NO_ARTIFACT_{step["id"]}'
    return 'CHAIN_STEPS_COMPLETE'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='advance the chain once and exit')
    parser.add_argument('--loop', action='store_true', help='advance until terminal, polling')
    parser.add_argument('--status', action='store_true', help='print the chain state')
    args = parser.parse_args(argv)
    if not (args.run or args.loop or args.status):
        parser.print_help()
        return 2
    steps = read_json(STEPS_PATH)['steps']
    if args.status:
        state = read_json(STATE_PATH) if STATE_PATH.is_file() else {'steps': {}}
        summary = []
        for step in steps:
            done = satisfied(step)
            entry = state.get('steps', {}).get(step['id'], {})
            summary.append({'id': step['id'], 'artifact_present': done,
                            'last_status': entry.get('status'),
                            'recorded_utc': entry.get('recorded_utc')})
        print(json.dumps({'schema': SCHEMA, 'stop_file_present': stop_present(),
                          'updated_utc': state.get('updated_utc'), 'steps': summary}, indent=2,
                         ensure_ascii=False))
        return 0
    outcome = run_chain(steps, once=True)
    if args.loop:
        while outcome.startswith('WAITING_'):
            # A waiting pass must refresh the live outcome, or CHAIN_STATE keeps advertising the last
            # terminal it wrote (an ABORTED_STOP from before a resume) to anyone reading the state.
            live = read_json(STATE_PATH) if STATE_PATH.is_file() else {}
            live['chain_outcome'] = outcome
            live['chain_outcome_utc'] = now_utc()
            write_json(STATE_PATH, live)
            time.sleep(POLL_SECONDS)
            outcome = run_chain(steps, once=True)
    state = read_json(STATE_PATH) if STATE_PATH.is_file() else {}
    state['chain_outcome'] = outcome
    state['chain_outcome_utc'] = now_utc()
    write_json(STATE_PATH, state)
    if not outcome.startswith('WAITING_'):
        # Any terminal state, including a halt or a not-admitted gate, gets a written summary built
        # from what actually exists on disk, so an unattended night still ends with a report.
        code, tail = launch({'argv': ['scripts/l1_chain_final_report.py', '--once'],
                             'timeout_seconds': 600})
        state['final_report_rc'] = code
        write_json(STATE_PATH, state)
        log(f'final report: rc={code} {tail[:200]}')
    print(json.dumps({'outcome': outcome}, ensure_ascii=False))
    return 0 if outcome in ('CHAIN_STEPS_COMPLETE', 'WAITING_PREDECESSOR', 'WAITING_GPU') else 3


if __name__ == '__main__':
    raise SystemExit(main())
