"""Freeze P2: one bounded learnable endgame head, then the student plus head with the corrector absent.

P04 established the mechanism this stage tests: the two remaining losses are the student's OWN downward z command
crossing the workspace floor, and the analytical corrector never touched those steps. P2 asks whether that behaviour
can live in student-side weights. The plan is built from the code constants (TrainSpec fields, residual contract,
permitted feature list) so the contract and the implementation cannot drift apart, and it is validated through the
same `residual_contract.validate_plan` the launcher will use before it refuses.
"""
from dataclasses import asdict

from manipulation_lab.learning import TrainSpec
from manipulation_lab.horizon_runtime import PLACEMENT_PLAN_PATH, PROVENANCE_PLAN_PATH, ABLATION_PLAN_PATH
from manipulation_lab.residual_contract import DECISIONS, INHERITED_BASE_VALUES, validate_plan
from manipulation_lab.residual_training import RESIDUAL_SCHEMA
from manipulation_lab.placement_feedback import DEFAULTS as FEEDBACK_DEFAULTS
from manipulation_lab.terminal_residual import DEFAULTS, FEATURE_NAMES, PERMITTED_FEATURES, VERSION
from manipulation_lab.storage import ROOT, PROJECT, digest, file_hash, read_json, write_json

P02_OPERATION = ROOT / '.runtime/control/operations/20261010_140459_placement_4e85dc1b'
P03_OPERATION = ROOT / '.runtime/control/operations/20261010_163715_ablation_b46149b3'
PROBE = ROOT / 'reports/placement_residual_preparation_20261011/INSTRUMENT_PROBE.json'
OUTPUT = ROOT / 'configs/cubeplace_residual_20261011/PLAN.json'
HEAD_RUN = '.runtime/training/cubeplace_residual_20261011_B_886102'
ARM_RUN = 'runs/evaluation/cubeplace_residual_20261011_B_886102_residual'


def main():
    if OUTPUT.exists():
        envelope = read_json(OUTPUT)
        if digest(envelope['payload']) != envelope['sha256']:
            raise ValueError('Existing P2 plan changed')
        validate_plan(envelope['payload'])
        print('Existing P2 plan retained and still passes its own contract')
        return
    for operation in (P02_OPERATION, P03_OPERATION):
        if read_json(operation / 'state.json')['status'] != 'COMPLETE':
            raise ValueError('P2 must follow the completed P02 and P03 cycles')
    if read_json(PROBE)['scope'] != 'cpu_head_training_and_supervisor_replay':
        raise ValueError('P2 budget must be frozen from the measured CPU head-training probe')
    if read_json(P03_OPERATION / 'results/RESULTS.json')['attribution'] != 'XY_DOMINANT':
        raise ValueError('P2 only makes sense after the P03 single-factor verdict')

    provenance = read_json(PROVENANCE_PLAN_PATH)['payload']
    placement = read_json(PLACEMENT_PLAN_PATH)['payload']
    ablation = read_json(ABLATION_PLAN_PATH)['payload']
    model = next(m for m in provenance['models'] if m['arm'] == 'B' and m['seed'] == 886102)
    p02_units = {u['id']: u for u in placement['units']}
    p03_units = {u['id']: u for u in ablation['units']}
    baseline = next(u for k, u in p02_units.items() if k == 'B_886102_baseline')
    assisted = p03_units['B_886102_xy_only']

    base_recipe = TrainSpec()
    training = {**asdict(base_recipe), **INHERITED_BASE_VALUES,
                'updates': int(probe_updates(PROBE)), 'batch_size': 4, 'learning_rate': 0.0001,
                'seed': 918602, 'sampler_seed': 918603, 'max_seconds': 600, 'checkpoint_every': 250,
                'device': 'cuda', 'purpose': 'development_only', 'resource_scope': 'shared_project',
                'train_subset_manifest': None, 'train_episode_manifest': None, 'pretrained_backbone_weights': None}
    units = [{'id': 'B_886102_head', 'kind': 'residual_training', 'model': 'B_886102',
              'label': 'B_886102 / 收尾残差头训练（CPU 预算已实测）', 'run': HEAD_RUN, 'active_cap_seconds': 600,
              'episode_cap': 0},
             {'id': 'B_886102_residual', 'kind': 'evaluation', 'model': 'B_886102',
              'label': 'B_886102 / 学生+残差头（无解析修正器）', 'run': ARM_RUN, 'execution_steps': 4,
              'episode_cap': 10, 'active_cap_seconds': 600, 'terminal_residual': 'B_886102_head'}]
    references = [{'id': 'P02_B_886102_baseline', 'model': 'B_886102', 'kind': 'evaluation', 'read_only': True,
                   'run': baseline['run'], 'feedback': dict(baseline['feedback']),
                   'source_operation': str(P02_OPERATION)},
                  {'id': 'P03_B_886102_xy_only', 'model': 'B_886102', 'kind': 'evaluation', 'read_only': True,
                   'run': assisted['run'], 'feedback': dict(assisted['feedback']),
                   'source_operation': str(P03_OPERATION)}]

    p = {'schema': 'cubeplace-residual-plan-v1', 'protocol': 'P2_TERMINAL_RESIDUAL_V1',
         'title': 'CubePlace P2 可学习收尾残差', 'stage_label': 'P2', 'operation_kind': 'cubeplace_residual',
         'selection_file': 'residual_selected.json',
         'models': [model], 'task_spec': provenance['task_spec'], 'environment_sha256': provenance['environment_sha256'],
         'initial_states': provenance['initial_states'], 'units': units, 'reference_units': references,
         'episode_cap': 10, 'active_cap_seconds': 1200, 'bootstrap_seed': provenance['bootstrap_seed'],
         'training': training, 'residual': {'version': VERSION, **DEFAULTS},
         'permitted_features': list(PERMITTED_FEATURES), 'feature_names': list(FEATURE_NAMES),
         'head_schema': RESIDUAL_SCHEMA, 'new_training_updates': training['updates'],
         'teacher_action_queries': 0, 'new_expert_data': 0, 'new_evaluation_expert_data': 0,
         'automatic_additional_budget': False, 'launch_disk_free_bytes': 5 * 1024**3,
         'disk_floor_bytes': 256 * 1024**2, 'gpu_capacity': provenance['gpu_capacity'],
         'closed_P02_operation': str(P02_OPERATION), 'closed_P03_operation': str(P03_OPERATION),
         'closed_P02_results_manifest': str(P02_OPERATION / 'results/RESULTS_MANIFEST.json'),
         'closed_P02_results_manifest_sha256': file_hash(P02_OPERATION / 'results/RESULTS_MANIFEST.json'),
         'closed_P03_results_manifest': str(P03_OPERATION / 'results/RESULTS_MANIFEST.json'),
         'closed_P03_results_manifest_sha256': file_hash(P03_OPERATION / 'results/RESULTS_MANIFEST.json'),
         'budget_probe': str(PROBE), 'budget_probe_sha256': file_hash(PROBE),
         'purpose': 'Test whether the endgame behaviour P04 located (planar aim plus a floor-below z descent) can be '
                    'carried by student-side weights so the task completes with the analytical corrector absent.',
         'primary': 'residual_unassisted - baseline_unassisted on the same ten paired development states, with zero '
                    'regression allowed on the states the unassisted baseline already completes',
         'unit_kind_contract': {'residual_training': 'head', 'evaluation': 'unassisted_arm'},
         'decision_table': {
             'DEVELOPMENT_SIGNAL': 'head training complete, primary >= +10.0 pp and no state that the unassisted '
                                   'baseline solved is lost; this only licenses a larger, separately authorised test',
             'NO_SIGNAL': 'head training complete but primary < +10.0 pp with no regression; keep the negative result, '
                          'do not re-seed or widen thresholds',
             'REGRESSION_BLOCKED': 'any state the unassisted baseline solved turns into a failure; the positive reading '
                                   'is blocked regardless of the mean difference',
             'HEAD_TRAINING_FAILED': 'the head did not reach its registered update count, so no capability claim is possible'},
         'confounds': {
             'C1_offline_visitation': 'the head is supervised on expert-state visitation with an emulated exec4 queue, '
                                      'so a null result cannot separate an unlearnable behaviour from missing coverage '
                                      'of the student state distribution',
             'C2_shared_arithmetic': 'the xy supervision target reuses the analytical helper arithmetic, so a positive '
                                      'result means the behaviour moved into weights with the helper absent, not a new '
                                      'strategy; residual policies are prior art (Johannink 2019)',
             'C3_single_scope': 'one optimizer seed (886102) and ten reused development states; not independent '
                                'confirmation, not novelty'},
         'not_a_success_redefinition': 'policy_failure, termination semantics, tolerances and the 18 mm success rule '
                                       'are unchanged; the assisted P03 arm stays a different category from a trained student'}
    assert all(u['feedback']['mode'] == m for u, m in zip(references, ('baseline', 'xy_only')))
    assert FEEDBACK_DEFAULTS.keys() == references[0]['feedback'].keys() - {'mode'}
    validate_plan(p)
    write_json(OUTPUT, {'payload': p, 'sha256': digest(p)})
    print(f"P2 prepared: head {training['updates']} updates <= 600 s development cap, then one unassisted 10-episode arm "
          f"against the closed P02 baseline and P03 assisted records; no teacher queries")


def probe_updates(path):
    """Freeze the update count from the probe's measured per-update cost, not from a wish.

    The registered budget must stay inside the development profile (<=1000 updates, <=600 s). The probe reports the
    measured CPU per-update seconds and the projection it used, so this line is arithmetic over a recorded number.
    """
    probe = read_json(path)
    measured = float(probe['per_update_seconds_cpu'])
    requested = int(probe['registered_updates'])
    if requested > 1000 or requested * measured > float(probe['projected_budget_seconds']):
        raise ValueError('P2 update count is not supported by the measured probe')
    return requested


if __name__ == '__main__':
    main()
