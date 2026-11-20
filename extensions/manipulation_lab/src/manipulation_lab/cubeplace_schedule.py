"""Registered serial units and fixed budget reservations for CubePlace memory."""
from .storage import ROOT, digest, file_hash, read_json


CONFIG_ROOT = ROOT / 'configs/cubeplace_memory_20261009'


def schedule(stage='development'):
    if stage not in ('development', 'confirmation'):
        raise ValueError('Unknown registered budget stage')
    freeze = read_json(CONFIG_ROOT / 'INITIAL_STATES.json')
    if digest(freeze['payload']) != freeze['sha256']:
        raise ValueError('Initial-state identity changed')
    prepared = read_json(CONFIG_ROOT / 'PREPARATION.json')
    units = []
    if stage == 'development':
        units.append({'id': 'CP1', 'kind': 'materials', 'run': 'runs/cubeplace_memory_20261009/cp1',
                      'active_cap_seconds': 600, 'episode_cap': 8})
        for job in prepared['jobs']:
            recipe = read_json(ROOT / job['config'])
            if recipe['updates'] != 10000 or recipe['max_seconds'] != 2400:
                raise ValueError('Training update or budget contract changed')
            units.append({'id': f"CP2_{job['arm']}_{job['seed']}", 'kind': 'training', **job,
                          'active_cap_seconds': 2400, 'episode_cap': 0,
                          'config_sha256': file_hash(ROOT / job['config'])})
    window, seconds = ('CP3', 20) if stage == 'development' else ('CP4', 40)
    units.append({'id': f'{window}_expert', 'kind': 'expert',
                  'run': f'runs/expert/cubeplace_memory_20261009_{window}_expert',
                  'active_cap_seconds': 600 if stage == 'development' else 1200,
                  'episode_cap': seconds})
    for job in prepared['jobs']:
        units.append({'id': f"{window}_{job['arm']}_{job['seed']}", 'kind': 'evaluation',
                      'run': f"runs/evaluation/cubeplace_memory_20261009_{window}_{job['arm']}_{job['seed']}",
                      'checkpoint': job['run'] + '/checkpoints/step_010000',
                      'arm': job['arm'], 'seed': job['seed'],
                      'active_cap_seconds': 600 if stage == 'development' else 1200,
                      'episode_cap': seconds})
    cap = 14400 if stage == 'development' else 7200
    reserved = sum(u['active_cap_seconds'] for u in units)
    if reserved > cap:
        raise ValueError('Registered unit budgets exceed stage cap')
    resource_policy = CONFIG_ROOT / 'GPU_ADMISSION_POLICY.json'
    return {'stage': stage, 'active_cap_seconds': cap, 'reserved_unit_seconds': reserved,
            'remaining_stage_overhead_seconds': cap - reserved,
            'episode_cap': sum(u['episode_cap'] for u in units),
            'freeze_sha256': file_hash(CONFIG_ROOT / 'INITIAL_STATES.json'),
            'resource_policy': {'path': resource_policy.relative_to(ROOT).as_posix(),
                                'sha256': file_hash(resource_policy)} if resource_policy.exists() else None,
            'seeds': [r['seed'] for r in freeze['payload'][window]], 'units': units,
            'status': 'REGISTERED_SCHEDULE; execution requires current preparation acceptance and explicit authorization'}


def remaining_budget(plan, observed):
    """Read cumulative unit measurements; never infer zero for a running unknown unit."""
    names = {u['id'] for u in plan['units']}
    if set(observed) - names:
        raise ValueError('Foreign unit in stage ledger')
    total = 0.
    for name, value in observed.items():
        import math
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('Unknown or invalid cumulative active time')
        total += value
    return {'used_seconds': total, 'remaining_seconds': max(0., plan['active_cap_seconds'] - total),
            'exhausted': total >= plan['active_cap_seconds']}
