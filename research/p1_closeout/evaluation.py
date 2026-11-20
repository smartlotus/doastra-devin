"""Hold diagnostic and one common-state 800-episode evaluation."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common, rollout, teacher_feature_bridge as bridge
from research.fte_followup.recovery_validation import ResetGuard, physical_initial_state, paired_effect
from .contract import ROOT, FTE_RUNS, SCREEN, read, digest
from .runtime import Budget, Paused, progress, bind


def model_names():
    return ['fte_6101', 'fte_6102', 'imagenet_frozen_6101', 'imagenet_frozen_6102',
            'imagenet_finetuned_6101', 'imagenet_finetuned_6102', 'teacher', 'hold']


class Hold:
    """Capture reset mocap XY once; absolute zero is not a hold action."""
    def __init__(self, backend):
        self.backend = backend
        self.target = None

    def chunk(self, window):
        if self.target is None:
            env = self.backend.env
            self.target = np.asarray(env.data.mocap_pos[env.mocap_id, :2], dtype=np.float32).copy()
        return np.tile(self.target, (6, 1))

    def synchronize(self): pass
    def close(self): pass


def server_for(cfg, root_run, name, backend, device='cuda'):
    if name == 'hold': return Hold(backend)
    if name == 'teacher': return rollout.TeacherSixServer(device)
    if name.startswith('fte_'):
        index = cfg['train_seeds'].index(int(name.rsplit('_', 1)[1]))
        run = FTE_RUNS[index]
        return bridge.FTE6Server(read(run / 'BRIDGE_CONFIG.json'), cfg['fte_checkpoints'][index], device=device, run_dir=run)
    from .model import Server
    from .training import load_checkpoint
    arm, seed = name.rsplit('_', 1)
    train_run = Path(root_run) / 'training' / name
    result = read(train_run / 'RESULT.json')
    pointer = train_run / 'CHECKPOINT.json'
    saved = load_checkpoint(pointer)
    if result['updates'] != cfg['train']['updates'] or saved['step'] != result['updates']:
        raise ValueError('evaluation needs the fixed complete training endpoint')
    if common.read_json(pointer)['current']['sha256'] != result['endpoint_checkpoint_sha256']:
        raise ValueError('selected endpoint checksum drift')
    return Server(cfg, arm, pointer, device)


def close(server):
    if hasattr(server, 'close'): server.close()
    elif hasattr(server, 'teacher'): server.teacher.close()
    import gc
    gc.collect()
    import torch
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def materialize(cfg, run, backend, *, diagnostic=False):
    run = Path(run)
    path = run / 'RESETS_MATERIALIZED.json'
    if path.exists(): return read(path)
    if diagnostic:
        payload = read(SCREEN)
        payload['purpose'] = 'historical 40-state diagnostic; not final test'
    else:
        e = cfg['evaluation']
        payload = rollout.materialize_dev_resets(backend, count=e['count'], base_seed=e['base_seed'],
                max_probe=e['probe_span'], condition=common.condition_for_cell('home'))
        payload['purpose'] = 'new fixed common home states; no checkpoint selection'
    for entry in payload['resets']:
        backend.reset(common.condition_for_cell('home'), entry['seed'])
        entry['initial_state_sha256'] = physical_initial_state(backend)[0]
    payload['contract_digest'] = cfg['digest']
    common.write_json(path, payload)
    return payload


def evaluate(cfg, root_run, run, name, *, diagnostic=False, device='cuda', backend_factory=None):
    from spatial.backend import RealBackend
    run = Path(run)
    cap = 'hold_diagnostic' if diagnostic else 'eval_teacher' if name == 'teacher' else 'eval_per_model'
    budget = Budget(run, cfg['caps_hours'][cap])
    backend = (backend_factory or RealBackend)(device)
    server = None
    try:
        reset_run = run.parent / ('diagnostic_states' if diagnostic else 'final_states')
        payload = materialize(cfg, reset_run, backend, diagnostic=diagnostic)
        bind(run, cfg, extra={'model': name, 'resets_digest': digest(payload)})
        rows = []
        for index, entry in enumerate(payload['resets']):
            key = f'{name}|home|{entry["seed"]}'
            saved = common.episode_unit(run, 'evaluation', key)
            if saved:
                rows.append(saved[0]); continue
            budget.tick()
            if server is None: server = server_for(cfg, root_run, name, backend, device)
            if isinstance(server, Hold): server.target = None
            guard = ResetGuard(backend, entry['initial_state_sha256'])
            def callback(event):
                progress(run, name, episodes_done=len(rows), episodes_planned=len(payload['resets']),
                         seed=entry['seed'], episode_step=event['step'])
                budget.tick()
            row, arrays = rollout.trajectory(guard, server, condition=common.condition_for_cell('home'),
                reset_seed=entry['seed'], inference_seed=1000000 + entry['seed'], mode='h6',
                horizon=6, executed_length=6, max_steps=cfg['evaluation']['steps'],
                record_images=index < 3, on_replan=callback)
            if not row['valid']: raise ValueError('materialized state became invalid; not a policy failure')
            row.update(model=name, initial_state_sha256=entry['initial_state_sha256'],
                       contact_definition='Fixed_Jaw vs T_block; sampled after environment step; other contacts may be missed',
                       teacher_online_queries=row['generations'] if name == 'teacher' else 0,
                       block_displacement_m=float(np.linalg.norm(arrays['block_xy'][-1] - arrays['block_xy'][0])),
                       ee_displacement_m=float(np.linalg.norm(arrays['ee_xy'][-1] - arrays['ee_xy'][0])),
                       first_success_step=row['steps'] if row['success'] else None)
            common.episode_unit(run, 'evaluation', key, row=row, arrays=arrays)
            rows.append(row)
            budget.tick()
            progress(run, name, episodes_done=len(rows), episodes_planned=len(payload['resets']))
        result = {'status': 'COMPLETE', 'model': name, 'diagnostic': diagnostic,
                  'rows': rows, 'summary': summarize(rows), 'contract_digest': cfg['digest']}
        common.write_json(run / 'RESULT.json', result)
        return result
    except Paused:
        return None
    finally:
        if server is not None: close(server)
        backend.close()


def wilson(successes, count):
    if not count: raise ValueError('no observations')
    z = 1.959963984540054
    p = successes / count
    centre = (p + z*z/(2*count)) / (1 + z*z/count)
    radius = z * np.sqrt(p*(1-p)/count + z*z/(4*count*count)) / (1 + z*z/count)
    return [float(centre - radius), float(centre + radius)]


def summarize(rows):
    if not rows or any(not r['valid'] for r in rows): raise ValueError('summary needs valid episodes')
    keys = [r['reset_seed'] for r in rows]
    if len(keys) != len(set(keys)): raise ValueError('duplicate reset outcomes')
    count = len(rows); successes = sum(r['success'] for r in rows)
    return {'count': count, 'successes': successes, 'success_rate': successes / count,
            'wilson_95': wilson(successes, count),
            'teacher_online_queries': sum(r.get('teacher_online_queries', 0) for r in rows),
            'failures_by_stage': {stage: sum(not r['success'] and r['stage'] == stage for r in rows)
                                  for stage in sorted({r['stage'] for r in rows})}}


def aggregate(cfg, run):
    run = Path(run)
    rows = {name: read(run / 'evaluation' / name / 'RESULT.json')['rows'] for name in model_names()}
    for name, value in rows.items():
        for row in value:
            saved = common.episode_unit(run / 'evaluation' / name, 'evaluation', f'{name}|home|{row["reset_seed"]}')
            if saved is None or saved[0] != row:
                raise ValueError('result row differs from committed trajectory receipt')
    for row in read(run / 'diagnostic/hold/RESULT.json')['rows']:
        saved = common.episode_unit(run / 'diagnostic/hold', 'evaluation', f'hold|home|{row["reset_seed"]}')
        if saved is None or saved[0] != row:raise ValueError('diagnostic receipt drift')
    expected = cfg['evaluation']['count']
    if any(len(x) != expected for x in rows.values()): raise ValueError('final evaluation incomplete; no zero filling')
    reference_keys = {r['reset_seed']: r['initial_state_sha256'] for r in rows['hold']}
    for value in rows.values():
        if {r['reset_seed']: r['initial_state_sha256'] for r in value} != reference_keys:
            raise ValueError('paired physical initial states differ')
    paired = {}
    for seed in cfg['train_seeds']:
        for arm in cfg['arms']:
            paired[f'fte_{seed}_vs_{arm}_{seed}'] = paired_effect(rows[f'{arm}_{seed}'], rows[f'fte_{seed}'])
        paired[f'fte_{seed}_vs_hold'] = paired_effect(rows['hold'], rows[f'fte_{seed}'])
        paired[f'fte_{seed}_vs_teacher'] = paired_effect(rows['teacher'], rows[f'fte_{seed}'])
    diagnostic = read(run / 'diagnostic/hold/RESULT.json')
    historical = read(ROOT / 'runs/fte_recovery_validation_20261008/screen/RESULT.json')['rows']['fte_baseline']
    result = {'status': 'COMPLETE', 'summary': {k: summarize(v) for k, v in rows.items()},
        'paired': paired, 'hold_diagnostic_vs_historical_fte': paired_effect(diagnostic['rows'], historical),
        'training_seed_level': 'two fixed trained models per recipe; reset-bootstrap intervals conditional on these models',
        'rows': rows, 'total_episodes': sum(map(len, rows.values())), 'contract_digest': cfg['digest']}
    common.write_json(run / 'ANALYSIS.json', result)
    return result
