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
    args = [sys.executable, '-u', '-B', '-m', 'research.ensemble_split.control', 'run',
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
            cycle_control.resume(child, note='User manually resumed the exact F3 run')


def verify_child(cfg, run, seed):
    from research.g2_diagnostic.runner import verified_unit
    job = config.model_cfg(config.effective_cfg(cfg, common.read_json(config.RUN / 'RESETS_MATERIALIZED.json')), seed)
    for arm in job['diagnostic']['arms']:
        for entry in job['diagnostic']['reset_payload']['resets']:
            saved = verified_unit(run, f'{seed}|{arm}|{entry["seed"]}', job)
            if saved is None or not saved[0]['valid'] or saved[0]['initial_state_sha256'] != entry['initial_state_sha256']:
                raise ValueError('completed F3 evidence incomplete or invalid')
            if 'captured_predicted_chunks' not in saved[1]:
                raise ValueError('completed F3 evidence lost its chunk provenance')


def parent_payload(cfg, run, results, reading):
    run = Path(run)
    seeds = cfg['diagnostic']['train_seeds']
    committed = {str(seed): len(list((run / f'model_{seed}' / 'units/diagnostic').glob('*.json')))
                 for seed in seeds}
    expected = len(cfg['diagnostic']['arms']) * cfg['diagnostic']['states']
    if any(value != expected for value in committed.values()):
        raise ValueError(f'F3 committed units {committed} do not match the planned {expected} per model')
    return {'status': 'COMPLETE', 'models': results, 'reading': reading,
            'committed_units_per_model': committed, 'total_episodes': int(sum(committed.values())),
            'contract_digest': cfg['digest'], 'method_admitted': False, 'new_training_executed': False,
            'teacher_action_queries': 0, 'independent_confirmation': False,
            'scientific_comparison_qualified': True, 'predicted_chunks_committed': True,
            'scientific_scope': 'three existing execution modes compared at a newly sampled development pool '
                                'with chunk provenance; not an independent confirmation, not a learned-policy '
                                'improvement, not novelty'}


def supervisor(cfg, run, note):
    run = Path(run); state = common.read_json(run / 'PIPELINE_STATE.json')
    if state['contract_digest'] != cfg['digest']: raise ValueError('parent identity mismatch')

    def save(status, **kw):
        state.update(status=status, **kw); common.write_json(run / 'PIPELINE_STATE.json', state)
    try:
        config.validate(cfg)
        with common.worker_session(run, stage='F3 independent model supervisor'):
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
                    process = subprocess.Popen([sys.executable, '-u', '-B', '-m', 'research.ensemble_split.control',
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
            reading = worker.decide(results, config.decision_gate(cfg))
            common.write_json(run / 'RESULT.json', parent_payload(cfg, run, results, reading))
            lines = ['# F3: temporal ensembling of the plan tail versus plan following and head-only execution',
                     '', 'All three arms use the unchanged model, the unchanged 15 mm / 5 degree success rule and no',
                     'teacher action query. h6 queries once per six executed actions; h1 and te query every step.',
                     'te executes the exp(-0.01*age)-weighted mean over every stored prediction covering the step.',
                     'Generated chunks are committed for the first time on this stack.', '',
                     '| Model | h6 / h1 / te | te-h6 (ensembling vs plan following) | te-h1 (ensembling vs head only) '
                     '| h1-h6 (F1 contrast, new pool) |', '|---|---|---|---|---|']
            for seed, value in results.items():
                s = value['summary']
                a = value['ensembling_vs_plan_following_te_minus_h6']
                b = value['ensembling_vs_head_only_te_minus_h1']
                c = value['head_only_vs_plan_following_h1_minus_h6']
                lines.append('| %s | %d / %d / %d of 40 | %+.2f pp %s p=%s | %+.2f pp %s p=%s | %+.2f pp %s |' % (
                    seed, s['baseline_h6']['successes'], s['baseline_h1']['successes'], s['baseline_te']['successes'],
                    a['difference_pp'], a['paired_bootstrap_95_percent_interval_pp'],
                    a['exact_two_sided_mcnemar_p'], b['difference_pp'],
                    b['paired_bootstrap_95_percent_interval_pp'], b['exact_two_sided_mcnemar_p'],
                    c['difference_pp'], c['paired_bootstrap_95_percent_interval_pp']))
            lines += ['', '## Lane provenance measured, not assumed', '',
                      '| Model | arm | mean chunk calls | tail/head displacement | executed vs head lane | wall s |',
                      '|---|---|---:|---:|---:|---:|']
            for seed, value in results.items():
                for arm, s in value['summary'].items():
                    lines.append('| %s | %s | %.1f | %.3f | %.6f | %.2f |' % (
                        seed, arm, s['mean_chunk_calls'], s['tail_over_head_mean'],
                        s['executed_vs_head_lane_mean'], s['mean_episode_wall_s']))
            lines += ['', '## Decision', '', 'Pre-registered reading: **%s**.' % reading['reading'], '',
                      reading['rule'], '',
                      'Equal-seed means: te-h6 %+.2f pp, te-h1 %+.2f pp.' % (
                          reading['primary_equal_seed_mean_pp'], reading['secondary_equal_seed_mean_pp']), '',
                      'An ensembled action is still the same trained student: this is not learned-policy '
                      'improvement, not independent confirmation and not a novelty claim. No additional budget '
                      'is triggered and no training is admitted by this run.', '']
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
        with common.worker_session(run, stage=f'F3 {seed} independent process', device='cuda'):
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
