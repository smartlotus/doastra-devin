"""FTE-6 cycle chain: the 2026-10-07 plan's execution order, auto-linked.

The plan (§5) fixes one default mainline with evidence-gated branches:

    A. deployment-fit diagnosis (fixed weights, three BN/deploy branches)
    B. FTE-6: teacher-only split -> feature cache -> pilot (fixed 64 windows)
       -> [G1 fit screen] -> full training over the 24 train episodes
    C. action replay from 4 training initial states -> [G2 executability]
       -> FTE-6 closed loop from those states -> [G3 real ability]
       -> 20-reset paired development evaluation (FTE-6 vs old BC)

This chain RUNS those stages in order as separate processes - each stage keeps
its own run directory, authorization, budget ledger, heartbeat and STOP
handling, so the operating surface stays the per-stage BATs and the read-only
monitor. What the chain adds is the authorized auto-linking the runtime rules
grant once the user dispatches it: no per-stage re-asking of the same
authorization, stage receipts, resumable re-entry (completed stages are
skipped, partial stages resume through their own unit receipts), and the
plan's written decision gates.

Gates read ONLY run receipts and apply the plan's registered rules:

* G1 (after the pilot): if the head cannot fit the fixed 64 windows below the
  working thresholds, the chain stops with ``STOPPED_E1_UNDERFIT`` - the plan's
  E1 branch (target/mask/optimization audit, optionally a truth-state
  diagnostic head) is a human decision, not an automatic retry;
* G2 (after the replay): zero successful replays is a material/executability
  finding (plan §5.C) - the chain stops with
  ``STOPPED_MATERIAL_EXECUTABILITY`` instead of blaming a student that never
  ran;
* G3 (after the training-state closed loop): zero successes means no real
  ability at the training states yet - the 20-reset development evaluation is
  not spent (``STOPPED_NO_TRAIN_STATE_ABILITY``).

Stopping the chain: place STOP in the chain directory - no further stage is
dispatched after the current one exits. A stage that pauses (its own STOP
file or budget exhaustion) is recorded as PAUSED and the chain stops behind
it; re-clicking the chain BAT resumes exactly where the receipts say. The
chain itself never claims a scientific result: the cycle report does that
from the stage receipts.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

DEFAULT_CHAIN_RUN = ROOT / 'runs/fte_chain_20261007'
DEFAULT_RBC_RUN = 'runs/rbc_spatial_seed5101_dc1b878fffb6'
DEFAULT_BRIDGE_RUN = 'runs/fte_bridge_20261007'
DEFAULT_FIT_RUN = 'runs/deployment_fit_20261007'

#: Per-stage GPU-hour caps from the plan's budget table (§10): A 1 h,
#: B 3 h total, C 2 h total. The chain never raises a cap on its own.
DEFAULT_STAGE_CAPS = {
    'deployment_fit': 1.0,
    'cache_features': 1.0,
    'train_pilot': 1.0,
    'train_full': 1.0,
    'replay': 0.5,
    'closed_loop_train': 0.5,
    'dev_eval': 1.0,
}


def write_json(path, payload):
    from research.skill_recovery.common import write_json as write
    write(path, payload)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def now_utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


class Chain:
    def __init__(self, run, *, user_note, stage_caps=None, rbc_run=DEFAULT_RBC_RUN,
                 bridge_run=DEFAULT_BRIDGE_RUN, fit_run=DEFAULT_FIT_RUN,
                 resets=20, include_rbc=False, python=None):
        self.run_dir = Path(run)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.user_note = user_note
        self.caps = dict(DEFAULT_STAGE_CAPS)
        if stage_caps:
            self.caps.update(stage_caps)
        self.rbc_run = rbc_run
        self.bridge_run = bridge_run
        self.fit_run = fit_run
        self.resets = resets
        self.include_rbc = include_rbc
        self.python = python or sys.executable
        self.state_path = self.run_dir / 'CHAIN_STATE.json'
        self.state = self._load_state()

    def _load_state(self):
        if self.state_path.is_file():
            return read_json(self.state_path)
        return {'schema': 'fte-chain-state-v1', 'created_utc': now_utc(),
                'user_note': self.user_note, 'stages': [], 'status': 'READY'}

    def _save(self):
        write_json(self.state_path, self.state)

    def stage_record(self, name):
        for record in self.state['stages']:
            if record['name'] == name:
                return record
        return None

    def _record(self, name, command, status, **extra):
        record = self.stage_record(name)
        if record is None:
            record = {'name': name, 'command': command, 'attempts': 0}
            self.state['stages'].append(record)
        record['attempts'] += 1
        record['status'] = status
        record['updated_utc'] = now_utc()
        record.update(extra)
        self._save()
        return record

    def stop_requested(self):
        return (self.run_dir / 'STOP').exists() or (ROOT / 'STOP').exists()

    def run(self):
        self.state['status'] = 'RUNNING'
        self._save()
        for stage in self._plan():
            name = stage['name']
            if self.stop_requested():
                self.state['status'] = 'STOPPED_BY_USER'
                self._save()
                return self.state
            record = self.stage_record(name)
            if record and record['status'] == 'COMPLETE':
                if stage.get('gate'):
                    verdict, reason = stage['gate'](self)
                    if verdict != 'PASS':
                        self.state['status'] = reason
                        self._save()
                        return self.state
                print(f"[chain] {name}: already COMPLETE, skipping", flush=True)
                continue
            print(f"[chain] {name}: dispatching -> {stage['run_dir']}", flush=True)
            status, detail = self._dispatch(stage)
            self._record(name, stage.get('command') or ' '.join(stage.get('module', [])),
                         status, **detail)
            if status != 'COMPLETE':
                self.state['status'] = f'PAUSED_AT_{name}' if status == 'PAUSED' \
                    else f'{status}_AT_{name}'
                self._save()
                return self.state
            gate = stage.get('gate')
            if gate:
                verdict, reason = gate(self)
                while verdict == 'WAIT' and not self.stop_requested():
                    self.state['status'] = reason
                    self._save()
                    write_json(self.run_dir / 'heartbeat.json', {
                        'status': 'RUNNING', 'stage': 'deployment diagnosis review',
                        'updated_utc': now_utc()})
                    time.sleep(2)
                    verdict, reason = gate(self)
                if self.stop_requested():
                    self.state['status'] = 'STOPPED_BY_USER'
                    self._save()
                    return self.state
                self._record(f'gate:{name}', '', verdict, gate_reason=reason)
                if verdict != 'PASS':
                    self.state['status'] = reason
                    self._save()
                    return self.state
        self.state['status'] = 'CHAIN_COMPLETE'
        self._save()
        return self.state

    def _dispatch(self, stage):
        # A parent heartbeat failure must not pay for already committed
        # episodes again. Reconcile the result with every checksum unit.
        if stage['name'] == 'dev_eval':
            result_dir = ROOT / stage['run_dir']
            result_path = result_dir / 'DEV_CLOSED_LOOP.json'
            if result_path.is_file():
                from research.skill_recovery.common import episode_unit, sha256_file
                payload = read_json(result_path)
                expected_names = {'fte6', 'old_bc', 'teacher'}
                if self.include_rbc:
                    expected_names.add('rbc')
                if set(payload['rows']) == expected_names and all(
                    len(rows) == self.resets for rows in payload['rows'].values()):
                    for name, rows in payload['rows'].items():
                        for row in rows:
                            key = f"{name}|{row['condition']}|{row['reset_seed']}|{payload['mode']}"
                            saved = episode_unit(result_dir, 'dev_eval', key)
                            if saved is None or saved[0] != row:
                                raise ValueError('completed evaluation unit drift')
                    return 'COMPLETE', {'reconciled_committed_result': True,
                                        'receipt_sha256': sha256_file(result_path),
                                        'log': str(result_path)}
        log_path = self.run_dir / 'logs' / f"{stage['name']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        record = self.stage_record(stage['name'])
        attempts = record['attempts'] if record else 0
        command = [self.python, '-u', '-B', '-m'] + stage['module'] + \
            stage['args'](self, attempts)
        with log_path.open('a', encoding='utf-8') as log:
            log.write(f'\n===== dispatch {now_utc()} =====\n')
            log.write(' '.join(command) + '\n')
            log.flush()
            process = subprocess.Popen(command, cwd=str(ROOT), stdout=log,
                                       stderr=subprocess.STDOUT)
            self.state['current_stage'] = stage['name']
            self.state['child_pid'] = process.pid
            self.state['current_run'] = str(ROOT / stage['run_dir'])
            self._save()
            while process.poll() is None:
                write_json(self.run_dir / 'heartbeat.json', {
                    'status': 'RUNNING', 'stage': stage['name'],
                    'child_pid': process.pid, 'updated_utc': now_utc()})
                # A whole-chain pause propagates to the active worker and
                # prevents dispatching any downstream stage.
                if self.stop_requested():
                    from research.skill_recovery.cycle_control import request_pause
                    target = ROOT / stage['run_dir']
                    if target.is_dir() and not (target / 'STOP').exists():
                        request_pause(target, note='chain pause', stage=stage['name'])
                time.sleep(1)
        run_dir = ROOT / stage['run_dir']
        paused = (run_dir / 'PAUSE_REQUEST.json').is_file() or \
            (run_dir / 'STOP').exists()
        exhausted = (run_dir / 'BUDGET_EXHAUSTED.json').is_file()
        if process.returncode != 0:
            return 'FAILED', {'returncode': process.returncode,
                              'log': str(log_path)}
        if exhausted:
            return 'BUDGET_EXHAUSTED', {'log': str(log_path)}
        if paused:
            return 'PAUSED', {'log': str(log_path)}
        return 'COMPLETE', {'log': str(log_path)}

    # ------------------------------------------------------------------ plan

    def _plan(self):
        stages = []
        if self.fit_run:
            stages.append({
                'name': 'deployment_fit', 'run_dir': self.fit_run,
                'module': ['research.skill_recovery.deployment_fit'],
                'args': lambda chain, attempts: [
                    '--rbc-run', str(ROOT / chain.rbc_run),
                    '--run', str(ROOT / chain.fit_run),
                    '--cap-hours', str(chain.caps['deployment_fit']),
                    '--user-note', chain.user_note],
                'gate': gate_deployment_route,
            })
        stages.append({
            'name': 'fte_split', 'run_dir': self.bridge_run,
            'module': ['research.skill_recovery.teacher_feature_bridge'],
            'args': lambda chain, attempts: ['split', '--run',
                                             str(ROOT / chain.bridge_run)],
        })
        stages.append({
            'name': 'cache_features', 'run_dir': self.bridge_run,
            'module': ['research.skill_recovery.teacher_feature_bridge'],
            'args': lambda chain, attempts: [
                'cache-features', '--run', str(ROOT / chain.bridge_run),
                '--cap-hours', str(chain.caps['cache_features']),
                '--user-note', chain.user_note],
        })
        stages.append({
            'name': 'train_pilot', 'run_dir': self.bridge_run,
            'module': ['research.skill_recovery.teacher_feature_bridge'],
            'args': lambda chain, attempts: [
                'train', '--run', str(ROOT / chain.bridge_run),
                '--stage', 'pilot',
                '--cap-hours', str(chain.caps['train_pilot']),
                '--user-note', chain.user_note],
            'gate': gate_pilot_fit,
        })
        stages.append({
            'name': 'train_full', 'run_dir': self.bridge_run,
            'module': ['research.skill_recovery.teacher_feature_bridge'],
            'args': lambda chain, attempts: [
                'train', '--run', str(ROOT / chain.bridge_run),
                '--stage', 'full',
                '--cap-hours', str(chain.caps['train_full']),
                '--user-note', chain.user_note],
        })
        stages.append({
            'name': 'replay', 'run_dir': self.bridge_run,
            'module': ['research.skill_recovery.teacher_feature_bridge'],
            'args': lambda chain, attempts: [
                'replay', '--run', str(ROOT / chain.bridge_run),
                '--cap-hours', str(chain.caps['replay']),
                '--user-note', chain.user_note],
            'gate': gate_replay,
        })
        stages.append({
            'name': 'closed_loop_train', 'run_dir': self.bridge_run,
            'module': ['research.skill_recovery.teacher_feature_bridge'],
            'args': lambda chain, attempts: [
                'closed-loop-train', '--run', str(ROOT / chain.bridge_run),
                '--cap-hours', str(chain.caps['closed_loop_train']),
                '--user-note', chain.user_note],
            'gate': gate_train_state_ability,
        })
        stages.append({
            'name': 'dev_eval', 'run_dir': f"{self.bridge_run}_dev",
            'module': ['research.skill_recovery.rollout'],
            'args': lambda chain, attempts: (
                ['dev-eval', '--fte6-run', str(ROOT / chain.bridge_run),
                 '--resets', str(chain.resets), '--condition', 'home',
                 '--mode', 'h6', '--run', str(ROOT / f"{chain.bridge_run}_dev"),
                 '--include-teacher',
                 '--cap-hours', str(chain.caps['dev_eval']),
                 '--user-note', chain.user_note]
                + (['--rbc-run', str(ROOT / chain.rbc_run)]
                   if chain.include_rbc else [])
            ),
        })
        return stages


# --------------------------------------------------------------------- gates

def gate_deployment_route(chain):
    """The scientific A->B decision is recorded against the actual diagnosis."""
    decision_path = chain.run_dir / 'A_ROUTE_DECISION.json'
    if not decision_path.is_file():
        return 'WAIT', 'AWAITING_A_ROUTE_DECISION'
    from research.skill_recovery.common import sha256_file
    decision = read_json(decision_path)
    result = ROOT / chain.fit_run / 'DEPLOYMENT_FIT_DIAGNOSIS.json'
    if decision.get('diagnosis_sha256') != sha256_file(result):
        return 'FAIL', 'STOPPED_A_DECISION_IDENTITY_MISMATCH'
    if decision.get('route') == 'FTE_BRIDGE':
        return 'PASS', decision['reason']
    return 'FAIL', 'STOPPED_FOR_BN_CLOSED_LOOP_VALIDATION'

def gate_pilot_fit(chain):
    """G1: the plan's working thresholds on the fixed pilot windows."""
    path = ROOT / chain.bridge_run / 'RESULT_FTE_PILOT.json'
    if not path.is_file():
        return 'FAIL', 'STOPPED_PILOT_RESULT_MISSING'
    result = read_json(path)
    if result.get('status') != 'COMPLETE':
        return 'FAIL', 'STOPPED_PILOT_INCOMPLETE'
    screen = result['fit_screen']
    if screen['coord_mae_mm']['below'] and screen['lane_l2_p95_mm']['below']:
        return 'PASS', ('pilot fit screen passed: '
                        f"{screen['coord_mae_mm']['value']} mm coord MAE, "
                        f"{screen['lane_l2_p95_mm']['value']} mm L2 p95")
    return 'FAIL', 'STOPPED_E1_UNDERFIT'


def gate_replay(chain):
    """G2: the recorded actions must still complete the task (plan §5.C)."""
    path = ROOT / chain.bridge_run / 'REPLAY_TRAIN_INITIAL_STATES.json'
    if not path.is_file():
        return 'FAIL', 'STOPPED_REPLAY_RESULT_MISSING'
    payload = read_json(path)
    if payload.get('replay_successes', 0) >= 1:
        return 'PASS', (f"replay successes: {payload['replay_successes']}/"
                        f"{len(payload['episodes'])}")
    return 'FAIL', 'STOPPED_MATERIAL_EXECUTABILITY'


def gate_train_state_ability(chain):
    """G3: real ability at the training states before the 20-reset spend."""
    path = ROOT / chain.bridge_run / 'FTE_CLOSED_LOOP_TRAIN_INITIAL_STATES.json'
    if not path.is_file():
        return 'FAIL', 'STOPPED_CLOSED_LOOP_RESULT_MISSING'
    payload = read_json(path)
    if payload.get('successes', 0) >= 1:
        return 'PASS', (f"training-state closed-loop successes: "
                        f"{payload['successes']}/{len(payload['episodes'])}")
    return 'FAIL', 'STOPPED_NO_TRAIN_STATE_ABILITY'


# ----------------------------------------------------------------------- CLI

def main(argv=None):
    from research.skill_recovery.common import detach_entry
    if detach_entry(__name__ if __name__ != '__main__' else
                    'research.skill_recovery.fte_chain',
                    list(sys.argv[1:] if argv is None else argv), DEFAULT_CHAIN_RUN):
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command')
    run_cmd = sub.add_parser('run', help='dispatch the cycle stages in order')
    run_cmd.add_argument('--chain-run', default=str(DEFAULT_CHAIN_RUN))
    run_cmd.add_argument('--rbc-run', default=DEFAULT_RBC_RUN)
    run_cmd.add_argument('--bridge-run', default=DEFAULT_BRIDGE_RUN)
    run_cmd.add_argument('--fit-run', default=DEFAULT_FIT_RUN)
    run_cmd.add_argument('--no-deployment-fit', action='store_true',
                         help='skip stage A (e.g. its diagnosis already ran)')
    run_cmd.add_argument('--include-rbc', action='store_true',
                         help='add the R-BC student to the dev evaluation')
    run_cmd.add_argument('--resets', type=int, default=20)
    run_cmd.add_argument('--cap', action='append', default=[],
                         metavar='STAGE=HOURS',
                         help='override one stage cap, e.g. train_full=1.5')
    run_cmd.add_argument('--user-note', required=True)
    args = parser.parse_args(argv)

    if args.command != 'run':
        parser.print_help()
        return 0
    caps = {}
    for item in args.cap:
        name, _, value = item.partition('=')
        if name not in DEFAULT_STAGE_CAPS:
            raise SystemExit(f'unknown stage {name!r}; known: '
                             f'{sorted(DEFAULT_STAGE_CAPS)}')
        caps[name] = float(value)
    chain = Chain(args.chain_run, user_note=args.user_note, stage_caps=caps,
                  rbc_run=args.rbc_run, bridge_run=args.bridge_run,
                  fit_run=None if args.no_deployment_fit else args.fit_run,
                  resets=args.resets, include_rbc=args.include_rbc)
    from research.skill_recovery.common import worker_session
    with worker_session(chain.run_dir, stage='chain', device='cpu'):
        state = chain.run()
    print(json.dumps({'status': state['status'],
                      'stages': [{ 'name': record['name'],
                                   'status': record['status']}
                                 for record in state['stages']]}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
