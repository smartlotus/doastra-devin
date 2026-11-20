"""Freeze a new inference-only question; never train, collect or evaluate."""
import importlib.util
import json

import numpy as np

from manipulation_lab.storage import ROOT, PROJECT, read_json, file_hash, digest, write_json
from manipulation_lab.cubeplace_unit import verify_final_models


def main():
    path = ROOT / 'configs/cubeplace_horizon_20261009/PLAN.json'
    if path.exists():
        value = read_json(path)
        if digest(value['payload']) != value['sha256']:
            raise ValueError('Horizon plan checksum mismatch')
        print('Existing frozen preparation retained: ' + str(path))
        return
    closed = PROJECT / 'reports/cubeplace_support_20261009/cp5/CLOSURE.json'
    closure = read_json(closed)
    if closure['status'] != 'CLOSED_REGISTERED_DEVELOPMENT_SCREEN_NOT_MET' or closure['cp4'] != 'NOT_ENTERED':
        raise ValueError('Original cycle must remain closed')
    verify_final_models()
    mod_spec = importlib.util.spec_from_file_location('horizon_registry', ROOT / 'scripts/run_c_base_competence_v2_20261001.py')
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    registry = module.harvest_registry()
    if registry['files_unreadable'] or registry['files_skipped_over_size']:
        raise ValueError('Incomplete registry coverage; cannot freeze fresh reset IDs')
    used = {int(x) for x in registry['seeds']}
    start = 914000
    while set(range(start, start + 20)) & used:
        start += 100
    recipes = []
    for seed in range(start, start + 20):
        rng = np.random.default_rng(seed)
        recipes.append({'seed': seed, 'object_xy': (np.array([.24, 0.]) + rng.uniform(-.008, .008, 2)).tolist(),
                        'goal_xy': (np.array([.24, .065]) + rng.uniform(-.008, .008, 2)).tolist(),
                        'control_target': [.22, -.04, .09], 'reset_profile': 'default'})
    previous = read_json(ROOT / 'configs/cubeplace_memory_20261009/PREPARATION.json')
    oldfreeze = read_json(ROOT / 'configs/cubeplace_memory_20261009/INITIAL_STATES.json')['payload']
    if set(r['seed'] for r in recipes) & {r['seed'] for k in ('CP3', 'CP4') for r in oldfreeze[k]}:
        raise ValueError('Do not reuse the old exposed or reserved evaluation windows')
    units = [{'id': 'expert', 'label': '专家参考', 'kind': 'expert', 'run': 'runs/expert/cubeplace_horizon_20261009_expert',
              'active_cap_seconds': 180, 'episode_cap': 20}]
    models = []
    for job in previous['jobs']:
        checkpoint = ROOT / job['run'] / 'checkpoints/step_010000'
        key = f"{job['arm']}_{job['seed']}"
        models.append({'arm': job['arm'], 'seed': job['seed'], 'checkpoint': checkpoint.relative_to(ROOT).as_posix(),
                       'checkpoint_sha256': file_hash(checkpoint / 'state.pt'),
                       'checkpoint_receipt_sha256': file_hash(checkpoint / 'checkpoint.json')})
        for steps in (4, 1):
            units.append({'id': f'{key}_H{steps}', 'label': f'{key} / 执行{steps}步', 'kind': 'evaluation', 'model': key,
                          'execution_steps': steps, 'run': f'runs/evaluation/cubeplace_horizon_20261009_{key}_H{steps}',
                          'active_cap_seconds': 400 if steps == 4 else 800, 'episode_cap': 20})
    oldop = ROOT / '.runtime/control/operations/20261009_195000_cubeplace_bcb1274a/request.json'
    source_files = read_json(oldop)['source']
    core = {p: source_files[p] for p in ('src/manipulation_lab/learning.py', 'src/manipulation_lab/dataset.py',
            'src/manipulation_lab/control_memory.py', 'src/manipulation_lab/env.py', 'src/manipulation_lab/specs.py')}
    if any(file_hash(ROOT / p) != h for p, h in core.items()):
        raise ValueError('Frozen model/data/control kernels changed; old capacity evidence cannot be reused')
    measurement = ROOT / '.runtime/resource_probes/cubeplace_memory_20261009_r3/RESOURCE_MEASUREMENT.json'
    payload = {'schema': 'cubeplace-horizon-plan-v1', 'protocol': 'H01_EXECUTION_FEEDBACK_V1',
               'title': 'CubePlace 动作执行步数诊断', 'old_cycle_closed': True,
               'closed_cycle_sha256': file_hash(closed), 'question': 'Does per-step feedback improve grasp/placement compared with executing four queued actions?',
               'intervention': 'execution_action_steps=1 versus 4; same fixed weights, input, task and initial states',
               'new_training_updates': 0, 'additional_expert_training_data': 0, 'initial_states': recipes,
               'task_spec': oldfreeze['task_spec'], 'environment_sha256': oldfreeze['environment_sha256'],
               'models': models, 'units': units, 'active_cap_seconds': 5400, 'episode_cap': 180,
               'launch_disk_free_bytes': 5 * 1024**3, 'disk_floor_bytes': 256 * 1024**2,
               'primary': 'control-memory B: equal-seed paired complete success difference H1-H4',
               'secondary': 'zero-channel A horizon contrast; stages, release distance, clipping and inference cost',
               'development_signal': {'mean_gain_min_pp': 10, 'each_seed_nonnegative': True, 'expert_min_successes': 16},
               'bootstrap_seed': 914099, 'automatic_additional_budget': False, 'confirmation_stage': None,
               'registry_audit': {k: registry[k] for k in ('files_scanned', 'files_unreadable', 'files_skipped_over_size')},
               'gpu_capacity': {'measurement_path': measurement.relative_to(ROOT).as_posix(), 'measurement_sha256': file_hash(measurement),
                                'unchanged_kernel_sha256': core, 'desktop_reserve_mib': 512, 'pressure_limit_percent': 90,
                                'scope': 'Reuse ACT batch4 plus dual-camera measurement conservatively for batch1 inference; horizons only change prediction queue/query frequency, not tensor dimensions. Not a reuse of old broad code identity.'}}
    if sum(u['active_cap_seconds'] for u in units) > payload['active_cap_seconds']:
        raise ValueError('Unit reservations exceed stage budget')
    write_json(path, {'payload': payload, 'sha256': digest(payload)})
    print(json.dumps({'plan': str(path), 'reset_start': start, 'complete_episode_cap': 180, 'new_training_updates': 0}))


if __name__ == '__main__':
    main()
