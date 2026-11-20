"""Fixed short CUDA diagnostic on already archived action contrasts."""
import argparse
import json
from pathlib import Path
import numpy as np
from research.skill_recovery import common, cycle_control
from research.p1_closeout.runtime import Budget, Paused, progress
from research.p1_closeout.contract import digest
from research.action_effect.model import require_gpu
from research.g2_diagnostic.control import status

ROOT = common.ROOT
PLAN = ROOT / 'plans/20261013_paired_state_probe'
REPORT = ROOT / 'reports/paired_state_probe_20261013'
RUN = ROOT / 'runs/paired_state_probe_20261013'
DATA = ROOT / 'reports/paired_state_feasibility_20261013/COMMON_HORIZON.npz'
ARMS = ('action_only', 'visual', 'visual_geometry')


def source_identity():
    paths = [Path(__file__), ROOT / 'research/p1_closeout/pipeline.py',
             ROOT / 'research/p1_closeout/runtime.py', ROOT / 'research/action_effect/model.py',
             ROOT / 'research/skill_recovery/cycle_control.py', ROOT / 'operations/paired_state_probe/entry.ps1']
    return {p.relative_to(ROOT).as_posix(): common.sha256_file(p) for p in paths} | common.runtime_source_identity()


def validate(cfg):
    assert cfg['digest'] == digest({k: v for k, v in cfg.items() if k != 'digest'})
    assert cfg['sources'] == source_identity()
    assert cfg['data_sha256'] == common.sha256_file(DATA)
    assert cfg['native_sha256'] == common.sha256_file(REPORT / 'NATIVE_ACCEPTANCE.json')


def dataset():
    with np.load(DATA, allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    keep = a['complete_h6'].astype(bool)
    a = {k: v[keep] for k, v in a.items()}
    assert len(a['y']) == 37 and a['is_train'].sum() == 31
    assert np.array_equal(a['x'][:, 0, :266], a['x'][:, 1, :266])
    return a


def features(a, fit, arm):
    """Train-only standardization; explicit action/state interactions.

    Each feature block has mean squared dimension scale, so adding six
    geometric coordinates does not silently dilute the visual block.
    """
    action = a['x'][:, :, 266:].astype(np.float64)
    am = action[fit].mean(axis=(0, 1))
    ast = np.maximum(action[fit].std(axis=(0, 1)), 1e-8)
    aa = (action - am) / ast / np.sqrt(12.)
    blocks = [aa]
    statistics = {'action_mean': am, 'action_scale': ast}
    for name, value in [('visual', a['x'][:, 0, :266]), ('geometry', a['pre_geometry'])]:
        if arm == 'action_only' or (name == 'geometry' and arm != 'visual_geometry'):
            continue
        value = value.astype(np.float64)
        mean = value[fit].mean(axis=0)
        scale = np.maximum(value[fit].std(axis=0), 1e-8)
        state = (value - mean) / scale / np.sqrt(value.shape[1])
        blocks.append((aa[:, :, :, None] * state[:, None, None, :]).reshape(len(aa), 2, -1))
        statistics[name + '_mean'] = mean
        statistics[name + '_scale'] = scale
    f = np.concatenate(blocks, axis=2)
    return f[:, 1] - f[:, 0], statistics


def solve(a, fit, arm, cfg):
    import torch
    d, statistics = features(a, fit, arm)
    weights = np.asarray([1. / np.sum(a['reset'][fit] == sid) for sid in a['reset'][fit]])
    weights /= weights.sum()
    z = torch.as_tensor(d, dtype=torch.float64, device='cuda:0')
    w = torch.as_tensor(np.sqrt(weights), dtype=torch.float64, device='cuda:0')
    zz = z[fit] * w[:, None]
    scale = torch.sum(zz * zz)
    if not torch.isfinite(scale) or scale <= 0:
        raise ValueError('No action contrast in this fixed training set')
    zz = zz / torch.sqrt(scale)
    target = torch.as_tensor((a['y'][:, 1] - a['y'][:, 0])[fit], dtype=torch.float64, device='cuda:0') * w
    gram = zz @ zz.T
    dual = torch.linalg.solve(gram + cfg['ridge_lambda'] * torch.eye(len(gram), dtype=torch.float64, device='cuda:0'), target)
    coefficient = zz.T @ dual / torch.sqrt(scale)
    prediction = z @ coefficient
    torch.cuda.synchronize()
    assert torch.isfinite(prediction).all()
    return prediction.cpu().numpy(), {'d': d, 'weights': weights, 'kernel_scale': scale.cpu().numpy(),
                                      'dual': dual.cpu().numpy(), 'coefficient': coefficient.cpu().numpy(), **statistics}


def fit_arm(a, arm, cfg, tick=lambda: None):
    fit = a['is_train'].astype(bool)
    tick()
    pred, saved = solve(a, fit, arm, cfg)
    oof = np.full(len(a['y']), np.nan)
    for sid in sorted(set(a['reset'][fit].tolist())):
        tick()
        pp, _ = solve(a, fit & (a['reset'] != sid), arm, cfg)
        oof[fit & (a['reset'] == sid)] = pp[fit & (a['reset'] == sid)]
    return {'prediction': pred, 'training_reset_oof': oof, **saved}


def summarize(a, prediction, keep):
    y = a['y'][:, 1] - a['y'][:, 0]
    info = keep & (np.abs(y) >= .001)
    correct = np.sign(prediction) == np.sign(y)
    per_reset = []
    for sid in sorted(set(a['reset'][keep].tolist())):
        k = keep & (a['reset'] == sid)
        ki = k & info
        per_reset.append({'reset': int(sid), 'contexts': int(k.sum()), 'informative': int(ki.sum()),
                          'correct': int(correct[ki].sum()), 'rmse': float(np.sqrt(np.mean((prediction[k] - y[k])**2))),
                          'zero_rmse': float(np.sqrt(np.mean(y[k]**2)))})
    return {'contexts': int(keep.sum()), 'informative': int(info.sum()), 'correct': int(correct[info].sum()),
            'macro_rmse': float(np.mean([r['rmse'] for r in per_reset])), 'per_reset': per_reset}


def native():
    REPORT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(616101)
    x = rng.normal(size=(8, 2, 278)).astype(np.float32)
    x[:, 1, :266] = x[:, 0, :266]
    a = {'x': x, 'pre_geometry': rng.normal(size=(8, 6)), 'y': rng.normal(size=(8, 2)),
         'is_train': np.array([True] * 6 + [False] * 2), 'reset': np.repeat(np.arange(4), 2)}
    cfg = {'ridge_lambda': .01}
    target = ROOT / '.runtime/paired_state_probe_native_20261013'
    with common.worker_session(target, stage='saved-state CUDA native', device='cuda:0'):
        gpu = require_gpu()
        full = [fit_arm(a, arm, cfg) for arm in ARMS]
        # An independent primal ridge equation, plus identical-action invariance.
        for material in full:
            fit = a['is_train'];d = material['d'][fit];w = material['weights'];c = material['coefficient'];s = material['kernel_scale']
            residual = d.T @ (w * (d @ c - (a['y'][:, 1] - a['y'][:, 0])[fit])) + cfg['ridge_lambda'] * s * c
            assert np.max(np.abs(residual)) < 1e-10
        identical = {**a, 'x': a['x'].copy()};identical['x'][0, 1, 266:] = identical['x'][0, 0, 266:]
        for arm in ARMS:
            assert np.array_equal(features(identical, a['is_train'], arm)[0][0], np.zeros_like(features(identical, a['is_train'], arm)[0][0]))
        # Retain the committed first arm; resume skips it and recomputes only remaining arms.
        common.atomic_npz(target / 'committed_action_only.npz', **full[0])
        before = common.sha256_file(target / 'committed_action_only.npz')
    with common.worker_session(target / 'resumed', stage='native resumed remaining units', device='cuda:0'):
        require_gpu()
        resumed = [fit_arm(a, arm, cfg) for arm in ARMS[1:]]
    for reference, candidate in zip(full[1:], resumed):
        assert reference.keys() == candidate.keys()
        assert all(np.array_equal(reference[k], candidate[k], equal_nan=True) for k in reference)
    assert before == common.sha256_file(target / 'committed_action_only.npz')
    common.write_json(REPORT / 'NATIVE_ACCEPTANCE.json', {'status': 'PASS', 'sources': source_identity(), 'gpu': gpu,
        'checks': ['CUDA float64 primal normal-equation residual below 1e-10', 'identical actions imply zero contrast features',
                   'committed first unit retained; remaining units exact across separate worker sessions'],
        'scope': 'Synthetic numerical/unit-reentry qualification; no real-label efficacy or injected process-crash test', 'formal_fits': 0})
    print('Saved-state probe numerical native PASS')


def execute(cfg):
    validate(cfg)
    state = common.read_json(RUN / 'PIPELINE_STATE.json')
    if state['status'] == 'COMPLETE':
        raise ValueError('Completed diagnostic retained')
    a = dataset();budget = Budget(RUN, cfg['cap_seconds'] / 3600.)
    outputs = {}
    with common.worker_session(RUN, stage='archived paired-state probe', device='cuda:0'):
        gpu = require_gpu()
        state.update(status='RUNNING');common.write_json(RUN / 'PIPELINE_STATE.json', state)
        try:
            for arm in ARMS:
                budget.tick()
                path = RUN / (arm + '.npz');receipt = RUN / (arm + '.json')
                if receipt.exists():
                    rr = common.read_json(receipt)
                    assert rr['contract_digest'] == cfg['digest'] and rr['sha256'] == common.sha256_file(path)
                    with np.load(path, allow_pickle=False) as f: outputs[arm] = {k: f[k] for k in f.files}
                    continue
                countpath = RUN / 'FIT_ATTEMPTS.json'
                def tick():
                    budget.tick()
                    count = common.read_json(countpath)['attempted'] if countpath.exists() else 0
                    if count >= cfg['max_attempted_solves']:
                        common.write_json(RUN / 'BUDGET_EXHAUSTED.json', {'reason': 'fixed solve allowance exhausted'})
                        raise Paused('fixed solve allowance exhausted')
                    common.write_json(countpath, {'attempted': count + 1, 'cap': cfg['max_attempted_solves']})
                outputs[arm] = fit_arm(a, arm, cfg, tick)
                validate(cfg)
                common.atomic_npz(path, **outputs[arm])
                common.write_json(receipt, {'contract_digest': cfg['digest'], 'sha256': common.sha256_file(path)})
                state['stages'][arm] = {'status': 'COMPLETE', 'run': str(RUN), 'sha256': common.sha256_file(path)}
                common.write_json(RUN / 'PIPELINE_STATE.json', state)
                progress(RUN, arm, groups_done=len(outputs), groups_planned=3, gpu=gpu)
            fit = a['is_train'].astype(bool)
            result = {'status': 'COMPLETE', 'contract_digest': cfg['digest'], 'gpu': gpu, 'arms': {}, 'records': [],
                      'new_rollouts': 0, 'new_teacher_queries': 0, 'actor_updates': 0, 'encoder_updates': 0, 'optimizer_updates': 0,
                      'scope': 'Fixed bilinear ridge diagnostic on previously inspected development data; no independent confirmation or information bound'}
            for arm, out in outputs.items():
                result['arms'][arm] = {'training_fit': summarize(a, out['prediction'], fit),
                    'training_reset_oof': summarize(a, out['training_reset_oof'], fit), 'historical_validation': summarize(a, out['prediction'], ~fit)}
                for i in range(len(a['y'])):
                    result['records'].append({'arm': arm, 'cell_id': str(a['cell_id'][i]), 'reset': int(a['reset'][i]), 'is_train': bool(fit[i]),
                        'true_difference': float(a['y'][i, 1] - a['y'][i, 0]), 'prediction': float(out['prediction'][i]),
                        'oof_prediction': float(out['training_reset_oof'][i]) if fit[i] else None})
            budget.tick();result['elapsed_budget_seconds'] = budget.state['spent_seconds']
            result['attempted_solves'] = common.read_json(RUN / 'FIT_ATTEMPTS.json')['attempted']
            common.write_json(RUN / 'RESULT.json', result);common.write_json(REPORT / 'RESULT.json', result)
            state.update(status='COMPLETE', completed_utc=common.now_utc(), result_sha256=common.sha256_file(RUN / 'RESULT.json'))
        except Paused as e:
            state.update(status='PAUSED', reason=str(e))
        except BaseException as e:
            state.update(status='FAILED', reason=f'{type(e).__name__}: {e}');raise
        finally:
            common.write_json(RUN / 'PIPELINE_STATE.json', state)


def main(argv=None):
    p = argparse.ArgumentParser();p.add_argument('action', choices=['native', 'prepare', 'launch', 'run', 'resume', 'pause', 'status', 'monitor'])
    p.add_argument('--user-note');p.add_argument('--detach', action='store_true');p.add_argument('--once', action='store_true');args = p.parse_args(argv)
    if args.action == 'native': return native()
    if args.action == 'prepare':
        if (PLAN / 'CONTRACT.json').exists() or (RUN / 'PIPELINE_STATE.json').exists(): raise ValueError('Existing preparation retained')
        acceptance = common.read_json(REPORT / 'NATIVE_ACCEPTANCE.json');assert acceptance['status'] == 'PASS' and acceptance['sources'] == source_identity()
        a = dataset();cfg = {'schema': 'saved-paired-state-probe-v1', 'sources': source_identity(), 'data_sha256': common.sha256_file(DATA),
            'native_sha256': common.sha256_file(REPORT / 'NATIVE_ACCEPTANCE.json'), 'ridge_lambda': .01, 'cap_seconds': 300,
            'planned_solves': 51, 'max_attempted_solves': 68, 'arms': list(ARMS), 'strict_h6_training_contexts': 31,
            'train_resets': sorted(set(a['reset'][a['is_train']].tolist())), 'historical_validation_resets': sorted(set(a['reset'][~a['is_train']].tolist())),
            'input_protocol': 'normalized action; action x train-standardized visual; privileged additionally action x six pre-action geometry coordinates; train-reset-balanced ridge; fixed lambda; no hyperparameter search',
            'scope': 'saved-data development diagnostic only; no fresh reset/rollout/teacher/actor/encoder update'}
        cfg['digest'] = digest(cfg);common.write_json(PLAN / 'CONTRACT.json', cfg)
        common.write_json(RUN / 'PIPELINE_STATE.json', {'status': 'READY', 'contract_digest': cfg['digest'], 'current_run': str(RUN), 'current_stage': 'three saved-data input arms', 'stages': {}})
        print({'status': 'PREPARED_NOT_LAUNCHED', 'digest': cfg['digest']});return
    if args.action == 'status': print(status(RUN));return
    if args.action == 'monitor':
        from research.p1_closeout.monitor import main as monitor
        return monitor(['--run', str(RUN)] + (['--once'] if args.once else []))
    if args.action == 'pause':
        if status(RUN)['status'] in ('COMPLETE', 'READY', 'UNKNOWN'): raise ValueError('No unfinished work to pause')
        print(cycle_control.request_pause(RUN, note='User requested saved-state diagnostic pause'));return
    if not args.user_note: raise ValueError('User-authorized execution note required')
    cfg = common.read_json(PLAN / 'CONTRACT.json');validate(cfg)
    if args.action in ('launch', 'resume'):
        import psutil
        with common.worker_session(RUN / 'dispatch', stage='saved-state launch reservation'):
            st = status(RUN)
            if st['status'] not in (['READY'] if args.action == 'launch' else ['PAUSED', 'FAILED']) or any(st[k] for k in ('owner_alive', 'dispatch_alive', 'launcher_alive')):
                raise ValueError('Only matching inactive unfinished diagnostic can dispatch')
            if args.action == 'resume':
                if (ROOT / 'STOP').exists(): raise ValueError('Global STOP retained')
                if (RUN / 'STOP').exists() or (RUN / 'PAUSE_REQUEST.json').exists(): cycle_control.resume(RUN, note=args.user_note)
            common.write_json(RUN / 'AUTHORIZATION.json', {'user_note': args.user_note, 'scope': cfg['scope'], 'contract_digest': cfg['digest']})
            state = common.read_json(RUN / 'PIPELINE_STATE.json');state.update(status='STARTING');common.write_json(RUN / 'PIPELINE_STATE.json', state)
            common.detach_entry('research.p1_closeout.pipeline', ['paired-state-probe', 'run', '--user-note', args.user_note, '--detach'], RUN)
            d = common.read_json(RUN / 'DISPATCH.json');d['created'] = psutil.Process(d['pid']).create_time();common.write_json(RUN / 'DISPATCH.json', d)
        return
    execute(cfg)


if __name__ == '__main__': main()
