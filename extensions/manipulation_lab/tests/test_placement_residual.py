"""P2 gates must be able to fire: privileged inputs, widened contracts, and a committed-episode schema.

Every case here is written so the assertion fails if the guard is removed or made vacuous. The supervisor numbers
are the rejections P04 actually captured, so the guard is tested against the failure it exists to prevent.
"""
import json
import shutil

import numpy as np
import pytest

from manipulation_lab.attempt_capture import BOX_HIGH, BOX_LOW, INITIAL_TARGET
from manipulation_lab.residual_contract import INHERITED_BASE_VALUES, DECISIONS, validate_plan
from manipulation_lab.residual_results import decide
from manipulation_lab.runner import verify_episode
from manipulation_lab.runtime import Blocked
from manipulation_lab.specs import TaskSpec, Truth, SuccessTracker
from manipulation_lab.storage import ROOT, digest, file_hash, inside, read_json, write_json
from manipulation_lab.terminal_residual import (DEFAULTS, FEATURE_NAMES, PERMITTED_FEATURES, VERSION, CommandMemory,
                                                apply_delta, audit_features, build_head, features, load_head,
                                                save_head, supervise, validate, workspace_bounds)

MD = 0.008
FLOOR = float(BOX_LOW[2])
CONFIG = validate({'version': VERSION, **DEFAULTS})
# Captured verbatim from the P04 committed traces (B_886102_xy_only, seeds 918003 step 160, 918004 step 72).
P04 = [(918003, [0.24331928126371685, 0.057234829337013016, 0.012082861958799007],
        [0.000497555573118643, -0.001303883648869547, -0.02079303552790431, -0.9304348339146258]),
       (918004, [0.2602014273449251, 0.07734424949457747, 0.014562498377273839],
        [-0.0009356688439736034, -0.005352293991621376, -0.40219262769853703, 0.9875776588665609])]
GOAL = [0.23317663881239226, 0.06715866450250788]


def margin(target):
    return float(np.minimum(np.asarray(target) - BOX_LOW, BOX_HIGH - np.asarray(target)).min())


def test_privileged_channel_names_are_refused_by_name():
    for bad in ('object_pose', 'table_contact', 'moving_contact', 'success', 'tracker_lifted', 'teacher_phase',
                'expert_label', 'ee_pose', 'truth_state', 'test_split'):
        with pytest.raises(ValueError, match='Forbidden privileged feature'):
            audit_features([bad])
    assert audit_features(FEATURE_NAMES) == list(FEATURE_NAMES)


def test_supervisor_turns_both_captured_rejections_into_accepted_commands():
    for seed, before, command in P04:
        assert margin(np.asarray(before) + np.asarray(command)[:3] * MD) < 0, 'fixture must still be the real rejection'
        suggested, info = supervise(goal_xy=GOAL, ee_xyz=before, target_xyz=before, command=command,
                                    max_delta=MD, floor_z=FLOOR, config=CONFIG)
        assert margin(before + np.asarray(suggested)[:3] * MD) > 0
        assert suggested[3] == command[3], 'the residual stage may not touch gripper semantics'
        assert abs(suggested[2] - command[2]) <= CONFIG['delta_max'], 'needed correction must fit the frozen bound'
        assert info['floor_guard_applied'] is True


def test_supervisor_is_transparent_xy_outside_the_window_and_never_moves_the_gripper():
    before = [0.22, -0.04, 0.09]
    command = [0.3, 0.3, 0.0, 1.0]
    suggested, info = supervise(goal_xy=GOAL, ee_xyz=before, target_xyz=before, command=command,
                                 max_delta=MD, floor_z=FLOOR, config=CONFIG)
    assert info['window_active'] is False and np.allclose(suggested[:3], command[:3])
    opening_far = [0.0, 0.0, 0.0, -1.0]
    suggested, info = supervise(goal_xy=GOAL, ee_xyz=before, target_xyz=before, command=opening_far,
                                max_delta=MD, floor_z=FLOOR, config=CONFIG)
    assert info['window_active'] is True and not np.allclose(suggested[:2], [0.0, 0.0])


def test_command_memory_stream_and_incremental_paths_agree():
    commands = np.array([[0.1, 0.0, -0.5, 1.0]] * 4 + [[0.1, 0.0, 0.9, 1.0]] * 5 + [[0.0, 0.0, 0.0, -1.0]] * 2)
    streamed_targets, streamed_carry = CommandMemory.from_stream(commands, start_target=INITIAL_TARGET, max_delta=MD)
    memory = CommandMemory(start_target=INITIAL_TARGET, max_delta=MD)
    for index, row in enumerate(commands):
        assert np.allclose(memory.target_xyz, streamed_targets[index])
        assert bool(memory.carry_seen) == bool(streamed_carry[index])
        memory.commit(row)
    assert streamed_carry.any(), 'a lift sequence must arm the endgame window at least once'


def test_features_reject_bad_shapes_and_nonfinite_values():
    good = dict(joint_fk_xyz=[.24, .05, .01], goal_xy=GOAL, target_xyz=[.24, .05, .012], command=[0., 0., 0., 1.],
                queue_offset=1, carry_seen=True, floor_z=FLOOR)
    assert features(**good).shape == (len(FEATURE_NAMES),)
    with pytest.raises(ValueError, match='Unexpected residual feature shape'):
        features(**{**good, 'goal_xy': [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError, match='Non-finite'):
        features(**{**good, 'joint_fk_xyz': [np.nan, 0.0, 0.0]})


def test_head_starts_exactly_transparent_and_the_bound_is_enforced():
    import torch
    head = build_head(CONFIG, torch)
    x = torch.zeros(3, len(FEATURE_NAMES))
    assert torch.count_nonzero(head(x)) == 0
    with pytest.raises(ValueError, match='exceeds the frozen bound'):
        apply_delta([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, CONFIG['delta_max'] + 0.2], delta_max=CONFIG['delta_max'])
    clipped, delta = apply_delta([0.9, 0.0, -0.2, 1.0], [0.5, 0.0, 0.0], delta_max=CONFIG['delta_max'])
    assert clipped[0] == pytest.approx(1.0) and delta[0] == pytest.approx(0.1), \
        're-clip must bound the executed command, not the raw sum'


def test_head_roundtrip_refuses_tampering_and_a_foreign_base_checkpoint(tmp_path):
    import torch
    directory = inside(ROOT / '.runtime/tmp/p2_head_roundtrip')
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    head = build_head(CONFIG, torch)
    receipt = save_head(directory / 'head', head=head, spec=CONFIG, base_checkpoint_sha256='a' * 64,
                        training_identity='b' * 64, step=3, torch=torch)
    loaded, checked = load_head(directory / 'head', expected_base_sha256='a' * 64, torch=torch)
    assert checked['sha256'] == receipt['sha256'] and loaded is not None
    with pytest.raises(ValueError, match='different student checkpoint'):
        load_head(directory / 'head', expected_base_sha256='c' * 64, torch=torch)
    (directory / 'head' / 'head.pt').write_bytes((directory / 'head' / 'head.pt').read_bytes() + b'\x00')
    with pytest.raises(ValueError, match='checksum mismatch'):
        load_head(directory / 'head', torch=torch)
    shutil.rmtree(directory, ignore_errors=True)


def test_workspace_bounds_are_read_from_the_environment_source():
    low, high = workspace_bounds()
    assert low.tolist() == [0.13, -0.12, 0.012] and high.tolist() == [0.32, 0.13, 0.21]


def _plan(tmp=None):
    p02 = '.runtime/control/operations/20261010_140459_placement_4e85dc1b/results/RESULTS_MANIFEST.json'
    p03 = '.runtime/control/operations/20261010_163715_ablation_b46149b3/results/RESULTS_MANIFEST.json'
    from manipulation_lab.placement_feedback import DEFAULTS as FEEDBACK_DEFAULTS
    model = {'arm': 'B', 'seed': 886102, 'checkpoint': 'x', 'checkpoint_sha256': 'a' * 64,
             'checkpoint_receipt_sha256': 'b' * 64}
    training = {'updates': 1000, 'batch_size': 4, 'learning_rate': 0.0001, 'seed': 918602, 'sampler_seed': 918603,
                'max_seconds': 600, 'checkpoint_every': 250, 'device': 'cuda', 'purpose': 'development_only',
                'resource_scope': 'shared_project', 'train_subset_manifest': None, 'train_episode_manifest': None,
                'pretrained_backbone_weights': None, **INHERITED_BASE_VALUES}
    return {'operation_kind': 'cubeplace_residual', 'automatic_additional_budget': False, 'episode_cap': 10,
            'active_cap_seconds': 1200, 'initial_states': [{'seed': 918000 + i} for i in range(10)],
            'models': [model], 'training': training, 'residual': CONFIG,
            'permitted_features': list(PERMITTED_FEATURES), 'feature_names': list(FEATURE_NAMES),
            'head_schema': 'cubeplace-terminal-residual-training-v1',
            'new_training_updates': training['updates'], 'teacher_action_queries': 0, 'new_expert_data': 0,
            'new_evaluation_expert_data': 0,
            'units': [{'id': 'B_886102_head', 'kind': 'residual_training', 'model': 'B_886102',
                       'run': '.runtime/training/cubeplace_residual_20261011_B_886102', 'active_cap_seconds': 600},
                      {'id': 'B_886102_residual', 'kind': 'evaluation', 'model': 'B_886102',
                       'run': 'runs/evaluation/cubeplace_residual_20261011_B_886102_residual', 'episode_cap': 10,
                       'active_cap_seconds': 600, 'execution_steps': 4, 'terminal_residual': 'B_886102_head'}],
            'reference_units': [{'id': 'p02_baseline', 'model': 'B_886102', 'read_only': True,
                                 'run': 'runs/evaluation/cubeplace_placement_20261010_B_886102_baseline',
                                 'feedback': {'mode': 'baseline', **FEEDBACK_DEFAULTS}},
                                {'id': 'p03_xy_only', 'model': 'B_886102', 'read_only': True,
                                 'run': 'runs/evaluation/cubeplace_placement_ablation_20261010_B_886102_xy_only',
                                 'feedback': {'mode': 'xy_only', **FEEDBACK_DEFAULTS}}],
            'closed_P02_results_manifest': p02, 'closed_P02_results_manifest_sha256': file_hash(ROOT / p02),
            'closed_P03_results_manifest': p03, 'closed_P03_results_manifest_sha256': file_hash(ROOT / p03),
            'decision_table': {name: name for name in DECISIONS}, 'primary': 'residual_unassisted - baseline_unassisted',
            'unit_kind_contract': {'residual_training': 'head', 'evaluation': 'unassisted_arm'}, 'protocol': 'P2_X'}


def test_the_registered_plan_contract_passes_and_pins_closed_evidence():
    assert validate_plan(_plan())['operation_kind'] == 'cubeplace_residual'
    plan = _plan()
    plan['closed_P03_results_manifest_sha256'] = '0' * 64
    with pytest.raises(Blocked, match='upstream closed evidence changed'):
        validate_plan(plan)


@pytest.mark.parametrize('mutate, message', [
    (lambda p: p['training'].update(updates=1001), 'development profile caps'),
    (lambda p: p['training'].update(max_seconds=601), 'development profile caps'),
    (lambda p: p['training'].update(purpose='research'), 'development_only'),
    (lambda p: p['training'].update(chunk_size=32), 'inherit the frozen student lineage'),
    (lambda p: p['units'][1].update(feedback={'mode': 'xy_only'}), 'must be unassisted'),
    (lambda p: p.update(feature_names=list(FEATURE_NAMES) + ['object_pose']), 'privileged channel'),
    (lambda p: p.update(permitted_features=list(PERMITTED_FEATURES) + ['object_truth']), 'privileged channel'),
    (lambda p: p.update(new_training_updates=999), 'exactly the head updates'),
    (lambda p: p.update(automatic_additional_budget=True), 'operation scope changed'),
    (lambda p: p['units'][1].update(terminal_residual='somewhere_else'), 'consume the head this stage commits'),
    (lambda p: p['units'][0].update(run='runs/training/somewhere'), 'development training root'),
    (lambda p: p['models'][0].update(seed=886101), 'only optimizer seed 886102'),
    (lambda p: p['reference_units'][0]['feedback'].update(mode='hold'), 'closed P02 unassisted baseline'),
    (lambda p: p['reference_units'][0].update(read_only=False), 'read-only records'),
    (lambda p: p.update(head_schema='something-else'), 'head training schema changed'),
    (lambda p: p.update(decision_table={k: v for k, v in p['decision_table'].items() if k != 'NO_SIGNAL'}),
     'register all four branches'),
    (lambda p: p.update(primary='assisted - baseline'), 'unassisted trained student'),
    (lambda p: p.update(teacher_action_queries=1), 'spends no teacher queries'),
    (lambda p: p.update(active_cap_seconds=900), 'frozen budget'),
])
def test_every_contract_widening_is_refused(mutate, message):
    plan = _plan()
    mutate(plan)
    with pytest.raises(Blocked, match=message):
        validate_plan(plan)


def test_residual_contract_refuses_a_parameter_scan():
    with pytest.raises(ValueError, match='no threshold/parameter scan'):
        validate({**CONFIG, 'delta_max': 0.9})
    with pytest.raises(ValueError, match='Unknown terminal residual contract'):
        validate({'version': VERSION, **DEFAULTS, 'extra': 1})


def test_verdict_table_is_the_one_the_analysis_uses():
    assert decide(20.0, [], True) == 'DEVELOPMENT_SIGNAL'
    assert decide(20.0, [918000], True) == 'REGRESSION_BLOCKED', 'a lost success case blocks the claim'
    assert decide(9.9, [], True) == 'NO_SIGNAL'
    assert decide(40.0, [], False) == 'NO_SIGNAL', 'incomplete evidence can never signal'


N = 2
SPEC = TaskSpec(task='cube_place', version='so100-v1-dev').to_dict()
HEAD_CONTRACT = {'schema': VERSION, 'sha256': 'a' * 64, 'head_step': 3, 'training_identity': 'b' * 64,
                 'contract': CONFIG, 'feature_names': list(FEATURE_NAMES), 'permitted_features': list(PERMITTED_FEATURES)}


def build(case, *, marker=True, arrays_extra=None, drop=()):
    directory = ROOT / '.runtime/tmp/p2_schema_test' / case
    shutil.rmtree(directory, ignore_errors=True)
    episode = directory / 'episodes' / '000'
    episode.mkdir(parents=True)
    arrays = {'action': np.tile([[0.1, 0.2, 0.3, 1.0]], (N, 1)), 'phase': np.array(['student_act'] * N),
              'time': np.arange(N + 1) / SPEC['control_hz'],
              'observation.state': np.tile([-0.22, -1.68, 1.64, 1.62, 0.22, 0.8], (N + 1, 1)),
              'object_pose': np.tile([0.243, -0.002, 0.0119, 1.0, 0.0, 0.0, 0.0], (N + 1, 1)),
              'goal_pose': np.tile([0.234, 0.057, 0.012, 1.0, 0.0, 0.0, 0.0], (N + 1, 1)),
              'ee_pose': np.tile([0.219, -0.04, 0.088, 0.0, 0.7, 0.0, 0.7], (N + 1, 1)),
              'linear_speed': np.zeros(N + 1), 'angular_speed': np.zeros(N + 1),
              'fixed_contact': np.zeros(N + 1, dtype=bool), 'moving_contact': np.zeros(N + 1, dtype=bool),
              'table_contact': np.ones(N + 1, dtype=bool), 'jaw_open': np.ones(N + 1, dtype=bool)}
    arrays.update(arrays_extra or {})
    for key in drop:
        arrays.pop(key)
    np.savez_compressed(episode / 'trace.npz', **arrays)
    identity = {'spec': SPEC, 'render': False, 'source': 'student_act_with_learned_terminal_residual'}
    if marker:
        identity['terminal_residual'] = HEAD_CONTRACT
    manifest = {'identity': identity, 'identity_hash': digest(identity), 'seeds': [918000]}
    write_json(directory / 'manifest.json', manifest)
    tracker = SuccessTracker(TaskSpec(**SPEC))
    for index in range(N + 1):
        tracker.update(Truth(**{k: arrays[k][index] for k in Truth.__dataclass_fields__}))
    write_json(episode / 'episode.json', {'index': 0, 'seed': 918000, 'identity': manifest['identity_hash'],
                                           'source': identity['source'], 'steps': N, 'success': bool(tracker.success),
                                           'lifted': bool(tracker.lifted), 'termination': 'policy_failure',
                                           'error': 'Action leaves the development workspace',
                                           'clipped_actions': 0, 'trace_sha256': file_hash(episode / 'trace.npz')})
    return episode, manifest


DELTA = np.tile([[0.05, -0.05, 0.1]], (N, 1))


def test_committed_residual_episode_passes_with_the_marker_and_array():
    episode, manifest = build('pass', arrays_extra={'residual_delta': DELTA})
    assert verify_episode(episode, manifest)['steps'] == N


def test_residual_array_without_the_marker_is_refused():
    episode, manifest = build('no_marker', marker=False, arrays_extra={'residual_delta': DELTA})
    with pytest.raises(ValueError, match='schema mismatch'):
        verify_episode(episode, manifest)


def test_marker_without_the_array_is_refused():
    episode, manifest = build('missing', arrays_extra={'residual_delta': DELTA}, drop=('residual_delta',))
    with pytest.raises(ValueError, match='schema mismatch'):
        verify_episode(episode, manifest)


def test_residual_delta_shape_and_bound_are_checked():
    episode, manifest = build('shape', arrays_extra={'residual_delta': np.tile([[0.0, 0.0, 0.0, 0.0]], (N, 1))})
    with pytest.raises(ValueError, match='Residual delta shape mismatch'):
        verify_episode(episode, manifest)
    episode, manifest = build('bound', arrays_extra={'residual_delta': np.tile([[0.6, 0.0, 0.0]], (N, 1))})
    with pytest.raises(ValueError, match='exceeds the frozen bound'):
        verify_episode(episode, manifest)


def test_the_residual_kind_is_routed_at_every_control_site():
    # A missing entry here silently fell through to the H01 horizon plan and displayed a 9-unit contract
    # instead of P2, so every routing site is asserted by behaviour plus the literal that enables it.
    import inspect
    from manipulation_lab import horizon_control, horizon_runtime, operator
    from manipulation_lab.cubeplace_monitor import snapshot
    assert horizon_runtime.plan_path_for('cubeplace_residual') == horizon_runtime.RESIDUAL_PLAN_PATH
    with pytest.raises(Blocked, match='Unknown diagnostic operation kind'):
        horizon_runtime.plan_path_for('cubeplace_nonsense')
    for name, source in (('operator.verify_request', inspect.getsource(operator.verify_request)),
                         ('operator.resume', inspect.getsource(operator.resume)),
                         ('operator.worker', inspect.getsource(operator.worker)),
                         ('monitor.snapshot', inspect.getsource(snapshot)),
                         ('control.main', inspect.getsource(horizon_control.main)),
                         ('control.selected', inspect.getsource(horizon_control.selected))):
        assert 'cubeplace_residual' in source, name + ' does not route the P2 kind'
    assert 'residual_selected.json' in inspect.getsource(horizon_control.selected)
    assert 'placement-residual-control' in (ROOT / 'scripts/run.ps1').read_text(encoding='utf-8')


def test_results_routing_selects_the_residual_module_for_the_frozen_plan():
    from manipulation_lab import residual_results
    from manipulation_lab.horizon_runtime import RESIDUAL_PLAN_PATH, load_plan, results_module
    assert results_module(load_plan(RESIDUAL_PLAN_PATH)) is residual_results
