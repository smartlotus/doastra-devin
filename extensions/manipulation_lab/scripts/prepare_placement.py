"""Freeze P02 after the completed H01 and train/validation placement audit."""
import importlib.util
import numpy as np
from manipulation_lab.storage import ROOT, PROJECT, read_json, write_json, digest, file_hash
from manipulation_lab.horizon_runtime import load_plan
from manipulation_lab.placement_feedback import DEFAULTS, MODES


def main():
    output = ROOT / 'configs/cubeplace_placement_20261010/PLAN.json'
    if output.exists():
        e = read_json(output)
        if digest(e['payload']) != e['sha256']:
            raise ValueError('Existing P02 plan changed')
        print('Existing P02 plan retained')
        return
    old = load_plan(verify_models=True)
    op = ROOT / read_json(ROOT / '.runtime/control/horizon_selected.json')['operation']
    result = read_json(op / 'results/RESULTS.json')
    if read_json(op / 'state.json')['status'] != 'COMPLETE' or not result['complete'] or result['development_signal']:
        raise ValueError('P02 must follow the completed negative H01')
    audit = PROJECT / 'reports/cubeplace_placement_20261010/OFFLINE_AUDIT.json'
    a = read_json(audit)
    if a['test_partition_arrays_opened'] or not a['no_new_episodes']:
        raise ValueError('Offline audit scope changed')
    module_spec = importlib.util.spec_from_file_location('p02_registry', ROOT / 'scripts/run_c_base_competence_v2_20261001.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    registry = module.harvest_registry()
    if registry['files_unreadable'] or registry['files_skipped_over_size']:
        raise ValueError('Incomplete reset registry')
    used = {int(s) for s in registry['seeds']}
    start = 918000
    while set(range(start, start + 10)) & used:
        start += 100
    recipes = []
    for seed in range(start, start + 10):
        rng = np.random.default_rng(seed)
        recipes.append({'seed': seed, 'object_xy': (np.array([.24, 0.]) + rng.uniform(-.008, .008, 2)).tolist(),
            'goal_xy': (np.array([.24, .065]) + rng.uniform(-.008, .008, 2)).tolist(),
            'control_target': [.22, -.04, .09], 'reset_profile': 'default'})
    units = [{'id': 'expert', 'label': '专家参考', 'kind': 'expert', 'episode_cap': 10,
              'active_cap_seconds': 120, 'run': 'runs/expert/cubeplace_placement_20261010_expert'}]
    for m in old['models']:
        key = f"{m['arm']}_{m['seed']}"
        for mode in MODES:
            units.append({'id': f'{key}_{mode}', 'model': key, 'label': f'{key} / ' + {'baseline': '原H4', 'hold': '仅延迟释放', 'align': '延迟+有限对准'}[mode],
                'kind': 'evaluation', 'execution_steps': 4, 'episode_cap': 10, 'active_cap_seconds': 240,
                'feedback': {'mode': mode, **DEFAULTS}, 'run': f'runs/evaluation/cubeplace_placement_20261010_{key}_{mode}'})
    gpu = dict(old['gpu_capacity'])
    gpu['unchanged_kernel_sha256'] = {**gpu['unchanged_kernel_sha256'], 'src/manipulation_lab/ee_fk.py': file_hash(ROOT / 'src/manipulation_lab/ee_fk.py')}
    gpu['scope'] = 'Same frozen ACT and dual128 renderer; analytical joint-FK feedback is CPU-only, no added network/tensor dimensions. Retained GPU capacity, not old broad source identity.'
    p = {'schema': 'cubeplace-placement-plan-v1', 'protocol': 'P02_PLACEMENT_FEEDBACK_V1',
        'title': 'CubePlace P02 放置收尾诊断', 'stage_label': 'P02', 'operation_kind': 'cubeplace_placement',
        'selection_file': 'placement_selected.json', 'models': old['models'], 'task_spec': old['task_spec'],
        'environment_sha256': old['environment_sha256'], 'initial_states': recipes, 'units': units,
        'episode_cap': 130, 'active_cap_seconds': 3600, 'bootstrap_seed': start + 99,
        'new_training_updates': 0, 'additional_expert_training_data': 0, 'automatic_additional_budget': False,
        'launch_disk_free_bytes': 5 * 1024**3, 'disk_floor_bytes': 256 * 1024**2, 'gpu_capacity': gpu,
        'closed_H01_operation': str(op), 'closed_H01_results_manifest_sha256': file_hash(op / 'results/RESULTS_MANIFEST.json'),
        'offline_audit': str(audit), 'offline_audit_sha256': file_hash(audit), 'old_cp4': 'NOT_ENTERED',
        'primary': 'B equal-seed paired align-minus-baseline complete success; hold isolates release delay',
        'development_signal': {'align_vs_baseline_min_pp': 15, 'align_vs_hold_min_pp': 10, 'each_B_seed_nonnegative': True, 'expert_min_successes': 8},
        'controller_scope': 'Student plus bounded analytical assistance; joints/FK and existing reset goal only; no object/contact/success truth enters controller; not a learned method or confirmation',
        'registry_audit': {k: registry[k] for k in ('files_scanned', 'files_unreadable', 'files_skipped_over_size')}}
    assert sum(u['active_cap_seconds'] for u in units) == 3000
    write_json(output, {'payload': p, 'sha256': digest(p)})
    print(f'P02 prepared: {start}..{start+9}, 130 episodes, 60 active minutes, no training')


if __name__ == '__main__':
    main()
