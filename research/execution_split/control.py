"""Reuse exact-run controls; isolate the two GPU model workers serially."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from research.skill_recovery import common, cycle_control
from research.g2_diagnostic import control as shared
from research.p1_closeout.runtime import progress, Paused
from research.followup_suite.resources import wait_for_lab
from . import config, worker


def dispatch(run, note):
    import os
    import psutil
    run = Path(run); log = run / 'logs' / f'dispatch-{time.time_ns()}.log'; log.parent.mkdir(exist_ok=True)
    request = run / f'DISPATCH_REQUEST_{time.time_ns()}.json'
    common.write_json(request, {'run': str(run), 'user_note': note, 'log': str(log)})
    args = [sys.executable, '-u', '-B', '-m', 'research.execution_split.control', 'run',
            '--run', str(run), '--user-note', note]
    flags = (subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP |
             subprocess.CREATE_BREAKAWAY_FROM_JOB) if os.name == 'nt' else 0
    with log.open('ab') as handle:
        process = subprocess.Popen(args, cwd=config.ROOT, stdout=handle, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, close_fds=True, creationflags=flags,
                                   start_new_session=os.name != 'nt')
    pid = process.pid
    try: created = psutil.Process(pid).create_time()
    except psutil.NoSuchProcess: created = 0.
    token = {'pid': pid, 'created': created, 'log': str(log),
             'method': 'direct detached process; breakaway from launcher job',
             'request': str(request), 'startup': 'WAITING_ACK'}
    common.write_json(run / 'DISPATCH.json', token)
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        current = common.read_json(run / 'PIPELINE_STATE.json')
        if common.owner_alive(run) or current['status'] in ('RUNNING', 'WAITING_RESOURCE', 'COMPLETE', 'PAUSED',
                                                            'TECHNICAL_VALIDATION_FAILED'):
            token['startup'] = 'WORKER_ACKNOWLEDGED'; common.write_json(run / 'DISPATCH.json', token)
            print(json.dumps({'status': 'WORKER_ACKNOWLEDGED', 'pid': pid, 'run': str(run), 'log': str(log)}))
            return
        if process.poll() is not None:
            token.update(startup='EXITED_BEFORE_ACK', returncode=process.returncode)
            common.write_json(run / 'DISPATCH.json', token)
            raise ValueError(f'worker exited before startup acknowledgement ({process.returncode}); '
                             f'retained log: {log}')
        time.sleep(.2)
    token['startup'] = 'PROCESS_LIVE_AWAITING_HEARTBEAT'
    common.write_json(run / 'DISPATCH.json', token)
    print(json.dumps({'status': token['startup'], 'pid': pid, 'run': str(run), 'log': str(log)}))


def resume_children(run):
    for seed in config.load()['diagnostic']['train_seeds']:
        child = Path(run) / f'model_{seed}'
        if common.owner_alive(child): raise ValueError('model worker still alive')
        if (child / 'BUDGET_EXHAUSTED.json').exists(): raise ValueError('model budget exhausted; no implicit extension')
        if (child / 'STOP').exists() or (child / 'PAUSE_REQUEST.json').exists():
            cycle_control.resume(child, note='User manually resumed the exact F2 run')


def verify_child(cfg, run, seed):
    from research.g2_diagnostic.runner import verified_unit
    job = config.model_cfg(config.rollout_cfg(cfg), seed)
    for arm in job['diagnostic']['arms']:
        for entry in job['diagnostic']['reset_payload']['resets']:
            saved = verified_unit(run, f'{seed}|{arm}|{entry["seed"]}', job)
            if saved is None or not saved[0]['valid'] or saved[0]['initial_state_sha256'] != entry['initial_state_sha256']:
                raise ValueError('completed F2 evidence incomplete or invalid')


def parent_payload(cfg, run, results, reading):
    """Build the aggregate receipt from committed units, not from the planned episode count."""
    run = Path(run)
    seeds = cfg['diagnostic']['train_seeds']
    committed = {str(seed): len(list((run / f'model_{seed}' / 'units/diagnostic').glob('*.json')))
                 for seed in seeds}
    expected = len(cfg['diagnostic']['arms']) * cfg['diagnostic']['states']
    if any(value != expected for value in committed.values()):
        raise ValueError(f'F2 committed units {committed} do not match the planned {expected} per model')
    return {'status': 'COMPLETE', 'models': results, 'reading': reading,
            'committed_units_per_model': committed, 'total_episodes': int(sum(committed.values())),
            'contract_digest': cfg['digest'], 'method_admitted': False,
            'scientific_comparison_qualified': True, 'new_training_executed': False,
            'teacher_action_queries': 0, 'anchor_episodes_rerun': 0,
            'scientific_scope': 'single-factor decomposition of the F1 h1 penalty on the '
                                'reused F1 development pool; no fresh-state, no independent '
                                'confirmation, no learned-policy improvement'}


def supervisor(cfg, run, note):
    run = Path(run); state = common.read_json(run / 'PIPELINE_STATE.json')
    if state['contract_digest'] != cfg['digest']: raise ValueError('parent identity mismatch')

    def save(status, **kw):
        state.update(status=status, **kw); common.write_json(run / 'PIPELINE_STATE.json', state)
    try:
        config.validate(cfg)
        with common.worker_session(run, stage='F2 independent model supervisor'):
            for seed in cfg['diagnostic']['train_seeds']:
                child = run / f'model_{seed}'; receipt = child / 'RESULT.json'; name = f'model_{seed}'
                previous = state['stages'].get(name)
                if previous and previous['status'] == 'COMPLETE':
                    if common.sha256_file(receipt) != previous['sha256']: raise ValueError('completed child drift')
                    verify_child(cfg, child, seed); continue
                if (run / 'STOP').exists(): save('PAUSED'); return
                child.mkdir(parents=True, exist_ok=True); log = run / 'logs' / f'{name}.log'
                log.parent.mkdir(exist_ok=True)
                with log.open('a', encoding='utf-8') as handle:
                    process = subprocess.Popen([sys.executable, '-u', '-B', '-m', 'research.execution_split.control',
                                                'seed', '--seed', str(seed), '--user-note', note],
                                               cwd=config.ROOT, stdout=handle, stderr=subprocess.STDOUT)
                    state['stages'][name] = {'status': 'RUNNING', 'run': str(child), 'log': str(log)}
                    save('RUNNING', current_stage=name, current_run=str(child), child_pid=process.pid)
                    while process.poll() is None:
                        progress(run, name, current_run=str(child), child_pid=process.pid)
                        if ((run / 'STOP').exists() or (config.ROOT / 'STOP').exists()) and not (child / 'STOP').exists():
                            cycle_control.request_pause(child, note='Authorized parent pause')
                        time.sleep(1)
                if (child / 'BUDGET_EXHAUSTED.json').exists(): save('BUDGET_EXHAUSTED'); return
                if (child / 'STOP').exists() or (child / 'PAUSE_REQUEST.json').exists(): save('PAUSED'); return
                if process.returncode or not receipt.exists():
                    save('FAILED', last_error=f'{name}: exit {process.returncode}; see {log}'); return
                result = common.read_json(receipt)
                if result['status'] != 'COMPLETE':
                    common.write_json(run / 'RESULT.json', {'status': 'TECHNICAL_VALIDATION_FAILED',
                                          'source': str(receipt), 'detail': result,
                                          'scientific_comparison_qualified': False})
                    save('TECHNICAL_VALIDATION_FAILED'); return
                verify_child(cfg, child, seed)
                state['stages'][name].update(status='COMPLETE', sha256=common.sha256_file(receipt))
                save('RUNNING')
            seeds = cfg['diagnostic']['train_seeds']
            results = {str(seed): common.read_json(run / f'model_{seed}/RESULT.json')['models'][str(seed)]
                       for seed in seeds}
            reading = worker.decide(results, cfg['split']['decision'])
            common.write_json(run / 'RESULT.json', parent_payload(cfg, run, results, reading))
            lines = ['# F2: queued-tail truncation versus conditioning recency', '',
                     'h6 and h1 are reused from F1\'s committed units (re-verified, not re-run).',
                     'The new arm replans every step like h1 but feeds the window captured at the block start.',
                     'States are F1\'s 20 development resets; no fresh-state or generalization claim is available.', '',
                     '| Model | h6 / frozen / h1 | truncation only (frozen-h6) | recency only (h1-frozen) | '
                     'chunk calls frozen vs h1 vs h6 |', '|---|---|---|---|---|']
            for seed, value in results.items():
                cost = value['instrumented_cost'][config.ARM]
                lines.append(f"| {seed} | {value['summary']['anchor_baseline_h6']['successes']}/20 / "
                             f"{value['summary'][config.ARM]['successes']}/20 / "
                             f"{value['summary']['anchor_baseline_h1']['successes']}/20 | "
                             f"{value['truncation_only_frozen_minus_h6']['difference_pp']:+.2f} pp "
                             f"{value['truncation_only_frozen_minus_h6']['paired_bootstrap_95_percent_interval_pp']} | "
                             f"{value['recency_only_h1_minus_frozen']['difference_pp']:+.2f} pp "
                             f"{value['recency_only_h1_minus_frozen']['paired_bootstrap_95_percent_interval_pp']} | "
                             f"{cost['mean_policy_calls']:.1f} / "
                             f"{cost['anchor_h1_mean_policy_calls']:.1f} / {cost['anchor_h6_mean_policy_calls']:.1f} |")
            lines += ['', f"Pre-registered reading: **{reading['reading']}**.", '', reading['rule'], '',
                      f"Equal-seed mean truncation {reading['primary_equal_seed_mean_pp']:+.2f} pp; "
                      f"recency {reading['secondary_equal_seed_mean_pp']:+.2f} pp.",
                      'Freeze evidence (must show zero within-block window mismatches):',
                      json.dumps({seed: value['freeze_evidence'] for seed, value in results.items()}), '',
                      'No additional budget is triggered and no training is admitted. A method contract still needs '
                      'a new plan, a disjoint confirmation pool and an explicit user launch instruction.', '']
            (run / 'RESULT_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
            save('COMPLETE', completed_utc=common.now_utc(), result_sha256=common.sha256_file(run / 'RESULT.json'))
    except BaseException as exc:
        if isinstance(exc, SystemExit) and str(exc).startswith('STOP present:'):
            common.write_json(run / 'PAUSE_REQUEST.json', {'boundary': 'supervisor admission'})
            save('PAUSED'); return
        save('FAILED', last_error=f'{type(exc).__name__}: {exc}'); raise


def seed_worker(seed, note):
    cfg = config.load(); config.validate(cfg); run = config.RUN / f'model_{seed}'
    if seed not in cfg['diagnostic']['train_seeds']: raise ValueError('unregistered seed')
    try:
        with common.worker_session(run, stage='resource admission'):
            try: wait_for_lab(run)
            except Paused: return
        with common.worker_session(run, stage=f'F2 {seed} independent process', device='cuda'):
            worker.execute(cfg, run, seed)
    except SystemExit as exc:
        if str(exc).startswith('STOP present:'):
            common.write_json(run / 'PAUSE_REQUEST.json', {'boundary': 'model admission'}); return
        raise


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == 'seed':
        parser = argparse.ArgumentParser()
        parser.add_argument('command'); parser.add_argument('--seed', type=int, required=True)
        parser.add_argument('--user-note', required=True)
        a = parser.parse_args(args); seed_worker(a.seed, a.user_note); return 0
    if args and args[0] == 'monitor':
        from .monitor import main as dashboard
        return dashboard(args[1:])
    shared.config = config; shared.dispatch = dispatch; shared.run_worker = supervisor
    shared.write_state = lambda run, state: common.write_json(Path(run) / 'PIPELINE_STATE.json', state)
    if args and args[0] == 'resume':
        current = shared.status(config.RUN)
        if current['owner_alive'] or current['dispatch_alive']: raise ValueError('parent is still alive')
        if current['status'] == 'TECHNICAL_VALIDATION_FAILED':
            raise ValueError('technical gate failed; retain the exact run and investigate before another version')
        config.validate(config.load()); resume_children(config.RUN)
    return shared.main(args)


if __name__ == '__main__':
    raise SystemExit(main())
