"""Match the shared-feature ridge penalty without using held-out outcomes."""
import argparse
from pathlib import Path
import numpy as np
from research import paired_state_probe as prior
from research.skill_recovery import common, cycle_control
from research.p1_closeout.contract import digest
from research.p1_closeout.runtime import Budget, Paused, progress
from research.action_effect.model import require_gpu
from research.g2_diagnostic.control import status

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261014_paired_state_penalty'
REPORT = ROOT / 'reports/paired_state_penalty_20261014'
RUN = ROOT / 'runs/paired_state_penalty_20261014'


def sources():
    files = ['research/paired_state_penalty.py', 'research/paired_state_probe.py', 'research/p1_closeout/pipeline.py',
             'research/p1_closeout/runtime.py', 'research/action_effect/model.py', 'research/skill_recovery/cycle_control.py',
             'operations/paired_state_penalty/entry.ps1']
    return {f: common.sha256_file(ROOT / f) for f in files} | common.runtime_source_identity()


def weighted_trace(a, fit, arm):
    d, _ = prior.features(a, fit, arm)
    weights = np.array([1. / np.sum(a['reset'][fit] == sid) for sid in a['reset'][fit]])
    weights /= weights.sum()
    return float(np.sum(weights[:, None] * d[fit]**2))


def matched_fit(a, fit):
    visual_scale = weighted_trace(a, fit, 'visual')
    geometry_scale = weighted_trace(a, fit, 'visual_geometry')
    assert visual_scale > 0 and geometry_scale >= visual_scale
    adjusted = .01 * geometry_scale / visual_scale
    pred, model = prior.solve(a, fit, 'visual', {'ridge_lambda': adjusted})
    model.update(prediction=pred, adjusted_lambda=np.asarray(adjusted),
                 reference_geometry_trace=np.asarray(geometry_scale), fit_mask=fit.astype(np.uint8))
    return model


def validate(cfg):
    assert cfg['digest'] == digest({k: v for k, v in cfg.items() if k != 'digest'})
    assert cfg['sources'] == sources()
    for p, value in cfg['inputs'].items():
        assert common.sha256_file(ROOT / p) == value


def native():
    REPORT.mkdir(parents=True, exist_ok=True)
    path = REPORT / 'NATIVE_ACCEPTANCE.json'
    if path.exists(): raise ValueError('Completed qualification retained')
    target = ROOT / '.runtime/paired_state_penalty_native_20261014'
    rng = np.random.default_rng(616102)
    x = rng.normal(size=(8, 2, 278)).astype(np.float32);x[:, 1, :266] = x[:, 0, :266]
    a = {'x': x, 'pre_geometry': rng.normal(size=(8, 6)), 'y': rng.normal(size=(8, 2)),
         'is_train': np.array([True]*6 + [False]*2), 'reset': np.repeat(np.arange(4), 2)}
    with common.worker_session(target, stage='matched penalty numerical native', device='cuda:0'):
        gpu = require_gpu();model = matched_fit(a, a['is_train'])
        fit = a['is_train'];d = model['d'][fit];w = model['weights'];c = model['coefficient']
        penalty = .01 * model['reference_geometry_trace']
        assert np.isclose(model['adjusted_lambda'] * model['kernel_scale'], penalty, atol=1e-12, rtol=1e-12)
        residual = d.T @ (w * (d @ c - (a['y'][:, 1] - a['y'][:, 0])[fit])) + penalty * c
        assert np.max(np.abs(residual)) < 1e-10
    common.write_json(path, {'status': 'PASS', 'sources': sources(), 'gpu': gpu,
        'checks': ['shared-feature penalty matches privileged arm without validation labels', 'independent primal equation residual below 1e-10'],
        'reused_numerical_path': 'unchanged paired_state_probe.features and CUDA float64 solve',
        'scope': 'One synthetic CUDA solve; no actor efficacy or new process-crash test'})
    print('Matched shared-penalty numerical qualification PASS')


def execute(cfg):
    validate(cfg);a = prior.dataset();train = a['is_train'].astype(bool)
    state = common.read_json(RUN / 'PIPELINE_STATE.json')
    if state['status'] == 'COMPLETE': raise ValueError('Closed result retained')
    budget = Budget(RUN, cfg['cap_seconds']/3600.)
    with common.worker_session(RUN, stage='matched penalty saved-data diagnostic', device='cuda:0'):
        gpu = require_gpu();state.update(status='RUNNING');common.write_json(RUN / 'PIPELINE_STATE.json', state)
        all_prediction = None;oof = np.full(len(a['y']), np.nan);folds = []
        try:
            for index, reset in enumerate([None] + cfg['training_resets']):
                budget.tick();key = 'all_fit' if reset is None else 'leave_' + str(reset)
                path = RUN / (key + '.npz');receipt = RUN / (key + '.json')
                if receipt.exists():
                    rr = common.read_json(receipt);assert rr['contract_digest'] == cfg['digest'] and rr['sha256'] == common.sha256_file(path)
                    with np.load(path, allow_pickle=False) as f:model = {k: f[k] for k in f.files}
                else:
                    cp = RUN / 'FIT_ATTEMPTS.json';count = common.read_json(cp)['attempted'] if cp.exists() else 0
                    if count >= cfg['max_attempted_solves']:
                        common.write_json(RUN / 'BUDGET_EXHAUSTED.json', {'reason': 'fixed solve allowance exhausted'});raise Paused('solve allowance exhausted')
                    common.write_json(cp, {'attempted': count+1, 'cap': cfg['max_attempted_solves']})
                    fit = train if reset is None else train & (a['reset'] != reset)
                    model = matched_fit(a, fit);validate(cfg)
                    common.atomic_npz(path, **model)
                    common.write_json(receipt, {'contract_digest': cfg['digest'], 'sha256': common.sha256_file(path)})
                expected = train if reset is None else train & (a['reset'] != reset)
                assert np.array_equal(model['fit_mask'].astype(bool), expected)
                if reset is None:all_prediction = model['prediction']
                else:oof[train & (a['reset'] == reset)] = model['prediction'][train & (a['reset'] == reset)]
                folds.append({'id': key, 'excluded_reset': reset, 'file': path.name, 'sha256': common.sha256_file(path),
                              'lambda': float(model['adjusted_lambda']), 'geometry_trace': float(model['reference_geometry_trace']),
                              'visual_trace': float(model['kernel_scale']), 'fit_contexts': int(expected.sum())})
                state['stages'][key] = {'status': 'COMPLETE', 'run': str(RUN), 'sha256': common.sha256_file(path)}
                common.write_json(RUN / 'PIPELINE_STATE.json', state);progress(RUN, key, groups_done=index+1, groups_planned=17, gpu=gpu)
            budget.tick()
            result = {'status': 'COMPLETE', 'contract_digest': cfg['digest'], 'gpu': gpu, 'folds': folds,
                'training_fit': prior.summarize(a, all_prediction, train), 'training_reset_oof': prior.summarize(a, oof, train),
                'historical_validation': prior.summarize(a, all_prediction, ~train),
                'records': [{'cell_id': str(a['cell_id'][i]), 'reset': int(a['reset'][i]), 'is_train': bool(train[i]),
                    'true_difference': float(a['y'][i,1]-a['y'][i,0]), 'prediction': float(all_prediction[i]),
                    'oof_prediction': float(oof[i]) if train[i] else None} for i in range(len(train))],
                'attempted_solves': common.read_json(RUN / 'FIT_ATTEMPTS.json')['attempted'], 'elapsed_seconds': budget.state['spent_seconds'],
                'actor_updates': 0, 'encoder_updates': 0, 'optimizer_updates': 0, 'new_rollouts': 0, 'teacher_queries': 0,
                'scope': 'Exploratory same-development-data regularization control; no independent confirmation or information bound'}
            common.write_json(RUN / 'RESULT.json', result);common.write_json(REPORT / 'RESULT.json', result)
            state.update(status='COMPLETE', completed_utc=common.now_utc(), result_sha256=common.sha256_file(RUN / 'RESULT.json'))
        except Paused as e:state.update(status='PAUSED', reason=str(e))
        except BaseException as e:state.update(status='FAILED', reason=f'{type(e).__name__}:{e}');raise
        finally:common.write_json(RUN / 'PIPELINE_STATE.json', state)


def main(argv=None):
    p = argparse.ArgumentParser();p.add_argument('action', choices=['native','prepare','launch','run','resume','pause','status','monitor'])
    p.add_argument('--user-note');p.add_argument('--detach',action='store_true');p.add_argument('--once',action='store_true');args=p.parse_args(argv)
    if args.action == 'native': return native()
    if args.action == 'prepare':
        if (PLAN/'CONTRACT.json').exists() or (RUN/'PIPELINE_STATE.json').exists():raise ValueError('Existing preparation retained')
        proof = common.read_json(REPORT/'NATIVE_ACCEPTANCE.json');assert proof['status']=='PASS' and proof['sources']==sources()
        inputs = ['reports/paired_state_feasibility_20261013/COMMON_HORIZON.npz','reports/paired_state_probe_20261013/RESULT.json',
                  'reports/paired_state_probe_20261013/SAVED_ARRAY_AUDIT.json','reports/paired_state_penalty_20261014/NATIVE_ACCEPTANCE.json']
        a=prior.dataset();cfg={'schema':'matched-paired-penalty-v1','sources':sources(),'inputs':{f:common.sha256_file(ROOT/f) for f in inputs},
            'training_resets':sorted(set(a['reset'][a['is_train']].tolist())),'planned_solves':17,'max_attempted_solves':18,'cap_seconds':300,
            'rule':'lambda_visual_fold = 0.01 * weighted_trace(visual_geometry_fold)/weighted_trace(visual_fold), fit inputs only',
            'scope':'fixed saved-data control only; zero new rollout/teacher/actor/encoder update'}
        cfg['digest']=digest(cfg);common.write_json(PLAN/'CONTRACT.json',cfg)
        common.write_json(RUN/'PIPELINE_STATE.json',{'status':'READY','contract_digest':cfg['digest'],'current_run':str(RUN),'current_stage':'17 matched-penalty solves','stages':{}})
        print({'status':'PREPARED_NOT_LAUNCHED','digest':cfg['digest']});return
    if args.action=='status':print(status(RUN));return
    if args.action=='monitor':
        from research.p1_closeout.monitor import main as monitor
        return monitor(['--run',str(RUN)]+(['--once'] if args.once else []))
    if args.action=='pause':
        if status(RUN)['status'] in ('COMPLETE','READY','UNKNOWN'):raise ValueError('No unfinished work to pause')
        print(cycle_control.request_pause(RUN,note='User requested matched-penalty diagnostic pause'));return
    if not args.user_note:raise ValueError('User-authorized execution note required')
    cfg=common.read_json(PLAN/'CONTRACT.json');validate(cfg)
    if args.action in ('launch','resume'):
        import psutil
        with common.worker_session(RUN/'dispatch',stage='matched-penalty launch reservation'):
            st=status(RUN)
            if st['status'] not in (['READY'] if args.action=='launch' else ['PAUSED','FAILED']) or any(st[k] for k in ('owner_alive','dispatch_alive','launcher_alive')):raise ValueError('Only inactive unfinished diagnostic can dispatch')
            if args.action=='resume':
                if (ROOT/'STOP').exists():raise ValueError('Global STOP retained')
                if (RUN/'STOP').exists() or (RUN/'PAUSE_REQUEST.json').exists():cycle_control.resume(RUN,note=args.user_note)
            common.write_json(RUN/'AUTHORIZATION.json',{'user_note':args.user_note,'contract_digest':cfg['digest'],'scope':cfg['scope']})
            state=common.read_json(RUN/'PIPELINE_STATE.json');state.update(status='STARTING');common.write_json(RUN/'PIPELINE_STATE.json',state)
            common.detach_entry('research.p1_closeout.pipeline',['paired-state-penalty','run','--user-note',args.user_note,'--detach'],RUN)
            d=common.read_json(RUN/'DISPATCH.json');d['created']=psutil.Process(d['pid']).create_time();common.write_json(RUN/'DISPATCH.json',d)
        return
    execute(cfg)


if __name__ == '__main__':main()
