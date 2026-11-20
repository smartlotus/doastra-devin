"""Freeze P03: separate planar aiming from height holding, and reuse the verified P02 arms.

P02 established that the combined terminal correction beats release-delay alone by +15 pp, but align
changes xy aiming and commanded-height holding together. P03 runs only the two single-factor conditions
on the same four-model-independent ten paired states, and reads P02's baseline/hold/align records as
reference units, so every contrast shares one physical initial state and one frozen checkpoint.
"""
from manipulation_lab.storage import ROOT, PROJECT, inside, read_json, write_json, file_hash, digest
from manipulation_lab.horizon_runtime import PLACEMENT_PLAN_PATH
from manipulation_lab.placement_feedback import DEFAULTS

P02_OPERATION = ROOT / '.runtime/control/operations/20261010_140459_placement_4e85dc1b'
OUTPUT = ROOT / 'configs/cubeplace_placement_ablation_20261010/PLAN.json'
EQUIVALENCE = ROOT / 'reports/placement_ablation_preparation_20261010/REUSED_ARM_EQUIVALENCE.json'
SEGMENTATION = PROJECT / 'reports/cubeplace_placement_20261010/RELEASE_TRACE_SEGMENTATION.json'
FACTORS = {'xy_only': '延迟+仅平面纠偏', 'height_only': '延迟+仅保持高度'}


def main():
    if OUTPUT.exists():
        envelope = read_json(OUTPUT)
        if digest(envelope['payload']) != envelope['sha256']:
            raise ValueError('Existing P03 plan changed')
        print('Existing P03 plan retained')
        return
    old = read_json(PLACEMENT_PLAN_PATH)['payload']
    if read_json(P02_OPERATION / 'state.json')['status'] != 'COMPLETE':
        raise ValueError('P03 must follow the completed P02')
    p02 = read_json(P02_OPERATION / 'results/RESULTS.json')
    if not (p02['complete'] and p02['development_signal'] and not p02['automatic_additional_budget']):
        raise ValueError('P03 requires the passed P02 combined signal, which is the only reason to separate it')
    if read_json(P02_OPERATION / 'request.json')['plan'] != old:
        raise ValueError('P02 plan file no longer matches the completed operation request')
    equivalence = read_json(inside(EQUIVALENCE))
    if equivalence['status'] != 'PASS' or equivalence['p02_results_manifest_sha256'] != file_hash(P02_OPERATION / 'results/RESULTS_MANIFEST.json'):
        raise ValueError('Reused-arm equivalence does not match the current P02 evidence')
    segmentation = read_json(SEGMENTATION)
    if segmentation['recorded_vs_rederived_disagreements'] or segmentation['episodes_analysed'] != 120:
        raise ValueError('Offline release segmentation is not trustworthy')

    models = [m for m in old['models'] if m['arm'] == 'B']
    if len(models) != 2:
        raise ValueError('P03 needs exactly the two B optimizer seeds')
    old_units = {u['id']: u for u in old['units'] if u['kind'] == 'evaluation'}
    reference_units, units = [], []
    for model in models:
        key = f"{model['arm']}_{model['seed']}"
        for mode in ('baseline', 'hold', 'align'):
            source = old_units[f'{key}_{mode}']
            reference_units.append({'id': f'{key}_{mode}', 'model': key, 'label': f'{key} / P02复用 ' + {'baseline': '原H4', 'hold': '仅延迟释放', 'align': '延迟+有限对准'}[mode],
                'kind': 'evaluation', 'execution_steps': 4, 'episode_cap': 10, 'active_cap_seconds': source['active_cap_seconds'],
                'feedback': dict(source['feedback']), 'run': source['run'], 'source_operation': str(P02_OPERATION), 'read_only': True})
        for mode, label in FACTORS.items():
            units.append({'id': f'{key}_{mode}', 'model': key, 'label': f'{key} / {label}', 'kind': 'evaluation',
                'execution_steps': 4, 'episode_cap': 10, 'active_cap_seconds': 240, 'feedback': {'mode': mode, **DEFAULTS},
                'run': f'runs/evaluation/cubeplace_placement_ablation_20261010_{key}_{mode}'})

    p = {'schema': 'cubeplace-ablation-plan-v1', 'protocol': 'P03_PLACEMENT_ABLATION_V1',
        'title': 'CubePlace P03 收尾纠偏单因子消融', 'stage_label': 'P03',
        'operation_kind': 'cubeplace_ablation', 'selection_file': 'ablation_selected.json',
        'models': models, 'task_spec': old['task_spec'], 'environment_sha256': old['environment_sha256'],
        'initial_states': old['initial_states'], 'units': units, 'reference_units': reference_units,
        'episode_cap': 40, 'active_cap_seconds': 1200, 'bootstrap_seed': old['bootstrap_seed'],
        'new_training_updates': 0, 'additional_expert_training_data': 0, 'automatic_additional_budget': False,
        'launch_disk_free_bytes': 5 * 1024**3, 'disk_floor_bytes': 256 * 1024**2, 'gpu_capacity': old['gpu_capacity'],
        'closed_P02_operation': str(P02_OPERATION), 'closed_P02_plan_sha256': digest(old),
        'closed_P02_results_manifest_sha256': file_hash(P02_OPERATION / 'results/RESULTS_MANIFEST.json'),
        'reused_arm_equivalence': str(EQUIVALENCE), 'reused_arm_equivalence_sha256': file_hash(inside(EQUIVALENCE)),
        'release_segmentation': str(SEGMENTATION), 'release_segmentation_sha256': file_hash(SEGMENTATION),
        'expert_reuse': {'source_operation': str(P02_OPERATION), 'successes': p02['expert_successes'],
                         'eligible': p02['expert_eligible'], 'replay_equivalence': str(EQUIVALENCE)},
        'comparisons': [['B', 'hold', 'xy_only'], ['B', 'hold', 'height_only'], ['B', 'hold', 'align'],
                        ['B', 'baseline', 'xy_only'], ['B', 'baseline', 'height_only'],
                        ['B', 'baseline', 'align']],
        'chart_modes': ['baseline', 'hold', 'xy_only', 'height_only'],
        'primary': 'B equal-seed paired xy_only-minus-hold and height_only-minus-hold complete success; '
                   'each isolates one component of the P02 combined correction',
        'development_signal': {'xy_vs_hold_min_pp': 10, 'height_vs_hold_max_pp': 2.5, 'height_vs_hold_min_pp': 10,
                               'xy_vs_hold_max_pp': 2.5, 'both_partial_min_pp': 5, 'each_B_seed_nonnegative': True},
        'attribution_rules': {'XY_DOMINANT': 'xy_only-hold >= 10pp and height_only-hold <= 2.5pp',
            'HEIGHT_DOMINANT': 'height_only-hold >= 10pp and xy_only-hold <= 2.5pp',
            'BOTH_PARTIAL': 'both factors >= 5pp and neither reaches 10pp alone',
            'INTERACTION_ONLY': 'both factors below 5pp while P02 recorded align-hold at +15pp',
            'INDETERMINATE': 'any unit incomplete, technical missing, or expert reuse unverifiable'},
        'controller_scope': 'Student plus bounded analytical assistance; joints/FK and the existing reset goal only; '
                            'no object/contact/success truth enters the controller; not a learned method or confirmation',
        'scope': 'Mechanism attribution on ten paired development states for the two B optimizer seeds only. '
                 'A_886102 and the never-triggering 886101 are reported as limits, not covered claims.'}
    assert sum(u['active_cap_seconds'] for u in units) == 960 and 960 < p['active_cap_seconds']
    assert sum(u['episode_cap'] for u in units) == 40
    assert len(p['initial_states']) == 10 and [s['seed'] for s in p['initial_states']] == [s['seed'] for s in old['initial_states']]
    write_json(OUTPUT, {'payload': p, 'sha256': digest(p)})
    print(f"P03 prepared: B_886101/B_886102 x xy_only/height_only on {p['initial_states'][0]['seed']}..{p['initial_states'][-1]['seed']}, "
          f"40 new episodes, 6 reused P02 reference units, 20 active minutes, no training")


if __name__ == '__main__':
    main()
