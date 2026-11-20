"""Train F4's two arms at 3x budget on the frozen cache and score them on F4's own 20 states."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout
from research.fte_followup.recovery_validation import ResetGuard
from research.p1_closeout.runtime import Budget, Paused, progress
from research.f4_learning import evaluate as f4_eval
from research.f4_learning import train as f4_train
from . import config


def _train_all(cfg, root):
    for arm in config.ARMS:
        for seed in config.SEEDS:
            child = root / 'training' / ('%s_%d' % (arm, seed))
            if (child / 'RESULT.json').exists():
                continue
            child.mkdir(parents=True, exist_ok=True)
            with common.worker_session(child, stage='P6 %s seed %d' % (arm, seed), device='cuda'):
                result = f4_train.train(cfg, child, seed, arm, device='cuda')
            if result is None:
                raise Paused('P6 training paused at %s_%d' % (arm, seed))


def _evaluate(cfg, root):
    from spatial.backend import RealBackend
    eval_root = root / 'evaluation'
    eval_root.mkdir(parents=True, exist_ok=True)
    resets = common.read_json(Path(cfg['evaluation']['resets']))['resets']
    feature_dim = int(cfg['feature_dim'])
    budget = Budget(eval_root, cfg['caps']['evaluation_hours'])
    backend = RealBackend('cuda')
    outcomes = {}
    try:
        for arm in config.ARMS:
            for seed in config.SEEDS:
                model = '%s_%d' % (arm, seed)
                child = eval_root / model
                child.mkdir(parents=True, exist_ok=True)
                server = None
                rows = []
                try:
                    for index, entry in enumerate(resets):
                        budget.tick()
                        key = '%s|%d' % (model, entry['seed'])
                        saved = common.episode_unit(child, 'evaluation', key)
                        if saved:
                            rows.append(saved[0])
                            continue
                        if server is None:
                            server = f4_eval.F4Server(cfg, root / 'training' / model,
                                                      feature_dim=feature_dim, device='cuda')
                        guard = ResetGuard(backend, entry['initial_state_sha256'])

                        def callback(event):
                            budget.tick()
                            progress(child, model, episodes_done=len(rows), episodes_planned=len(resets),
                                     seed=entry['seed'], episode_step=event['step'])
                            progress(eval_root.parent, model, current_run=str(child), episodes_done=len(rows),
                                     episodes_planned=len(resets), seed=entry['seed'],
                                     episode_step=event['step'])

                        row, arrays = rollout.trajectory(guard, server,
                                                         condition=common.condition_for_cell('home'),
                                                         reset_seed=entry['seed'],
                                                         inference_seed=1000000 + entry['seed'],
                                                         mode='h6', horizon=6, executed_length=6,
                                                         max_steps=1000, record_images=False,
                                                         on_replan=callback)
                        if not row['valid']:
                            raise ValueError('P6 reset fingerprint mismatch at %d' % entry['seed'])
                        action = np.asarray(arrays['action_xy'], dtype=np.float64)
                        row.update(model=model, initial_state_sha256=entry['initial_state_sha256'],
                                   mean_abs_first150=round(float(np.abs(action[:150]).mean()), 6))
                        common.episode_unit(child, 'evaluation', key, row=row, arrays=arrays)
                        rows.append(row)
                finally:
                    f4_eval._close(server)
                outcomes[model] = {'successes': sum(1 for row in rows if row['success']),
                                   'states': len(rows),
                                   'invalid': sum(1 for row in rows if not row['valid'])}
    finally:
        backend.close()
    return outcomes


def run(cfg, note):
    root = Path(cfg['run'])
    config.validate(cfg)
    common.write_json(root / 'PIPELINE_STATE.json',
                      {'status': 'RUNNING', 'contract_digest': cfg['digest'], 'user_authorization': note,
                       'created_utc': common.now_utc()})
    _train_all(cfg, root)
    outcomes = _evaluate(cfg, root)
    reading = config.reading(outcomes, cfg)
    report = dict(reading)
    report.update({'contract_digest': cfg['digest'], 'updates': cfg['train']['updates'],
                   'episodes': sum(item['states'] for item in outcomes.values()),
                   'per_model_invalid': {model: item['invalid'] for model, item in outcomes.items()},
                   'mean_abs_action_first150': {},
                   'train_budgets': {}, 'evaluation_budget': {},
                   'new_states_materialized': 0, 'teacher_action_queries': 0,
                   'independent_confirmation': False, 'scientific_scope': cfg['scientific_scope']})
    for model in sorted(outcomes):
        child = root / 'evaluation' / model / 'units/evaluation'
        values = [json.loads(receipt.read_text(encoding='utf-8'))['row']['mean_abs_first150']
                  for receipt in sorted(child.glob('*.json'))]
        report['mean_abs_action_first150'][model] = round(float(np.mean(values)), 6)
        ledger = root / 'training' / model / 'budget_ledger.json'
        if ledger.exists():
            data = json.loads(ledger.read_text(encoding='utf-8'))
            report['train_budgets'][model] = [round(data['spent_seconds'], 1), data['cap_seconds']]
    ledger = root / 'evaluation/budget_ledger.json'
    data = json.loads(ledger.read_text(encoding='utf-8'))
    report['evaluation_budget'] = [round(data['spent_seconds'], 1), data['cap_seconds']]
    common.write_json(root / 'RESULT.json', report)
    common.write_json(root / 'PIPELINE_STATE.json',
                      dict(common.read_json(root / 'PIPELINE_STATE.json'), status='COMPLETE',
                           completed_utc=common.now_utc(), result_sha256=common.sha256_file(root / 'RESULT.json')))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'status'])
    parser.add_argument('--user-note')
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.command == 'prepare':
        cfg = config.prepare()
        print(json.dumps({'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest'],
                          'trainings': len(config.ARMS) * len(config.SEEDS), 'episodes': cfg['episodes'],
                          'f4_baseline': cfg['f4_baseline_at_3000_updates']}))
        return 0
    if args.command == 'status':
        path = Path(config.RUN) / 'PIPELINE_STATE.json'
        state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'status': 'PREPARED_NOT_LAUNCHED'}
        state['trainings_complete'] = len(list((Path(config.RUN) / 'training').glob('*/RESULT.json')))
        state['episodes_committed'] = len(list((Path(config.RUN) / 'evaluation').glob('*/units/evaluation/*.json')))
        print(json.dumps(state))
        return 0
    if not args.user_note:
        raise ValueError('explicit launch note required')
    cfg = config.load()
    try:
        print(json.dumps(run(cfg, args.user_note), indent=2, ensure_ascii=False))
    except BaseException as exc:
        path = Path(cfg['run']) / 'PIPELINE_STATE.json'
        state = json.loads(path.read_text(encoding='utf-8'))
        state.update(status='PAUSED' if isinstance(exc, Paused) else 'FAILED',
                     last_error='%s: %s' % (type(exc).__name__, exc))
        common.write_json(path, state)
        raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
