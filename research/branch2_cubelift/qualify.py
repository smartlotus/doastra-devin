"""B2-1 CPU contract qualification; no native environment or policy construction."""
import ast
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import types
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'extensions/manipulation_lab'
REPORT = ROOT / 'reports/branch2_cubelift_20261019_232127'


def main():
    rows = list(csv.DictReader((REPORT / 'STAGE_TABLE.csv').open(encoding='utf-8-sig')))
    run = (ROOT / rows[0]['parent_episode']).parents[1]
    with zipfile.ZipFile(run / 'source.zip') as archive:
        spec_source = archive.read('src/manipulation_lab/specs.py')
        env_source = archive.read('src/manipulation_lab/env.py').decode()
        feedback_source = archive.read('src/manipulation_lab/placement_feedback.py').decode()
        eval_source = archive.read('src/manipulation_lab/evaluation.py').decode()
        dataset_source = archive.read('src/manipulation_lab/dataset.py').decode()
    m = types.ModuleType('b2_qualification_frozen_specs')
    sys.modules[m.__name__] = m
    exec(compile(spec_source, 'frozen_specs', 'exec'), m.__dict__)
    place = m.TaskSpec()
    lift = replace(place, task='cube_lift')
    env_tree = ast.parse(env_source)
    scene_node = next(n for n in env_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'scene_xml')
    namespace = {'ET': ET, 'LAB_ROOT': LAB}
    exec(compile(ast.Module(body=[scene_node], type_ignores=[]), 'frozen_scene_xml', 'exec'), namespace)
    scene_place, scene_lift = namespace['scene_xml'](place), namespace['scene_xml'](lift)
    assert scene_place == scene_lift
    xml = ET.fromstring(scene_lift)
    assert float(xml.find('option').get('timestep')) == .002
    assert not [n for n in ast.walk(env_tree) if isinstance(n, ast.Attribute) and n.attr == 'task']
    checks = {}
    good = m.Truth((.24, 0., .05, 1., 0., 0., 0.), (.24, .065, .012, 1., 0., 0., 0.),
                   (.24, 0., .05, 1., 0., 0., 0.), .01, .1, True, True, False, False)

    def result(truths):
        t = m.SuccessTracker(lift)
        states = []
        for truth in truths:
            t.update(truth)
            states.append(t.state())
        return states

    assert not result([good] * 4)[-1]['success']
    assert result([good] * 5)[-1]['success']
    checks['four_fail_five_pass'] = True
    for name, bad in [('height', replace(good, object_pose=(.24, 0., .041, 1., 0., 0., 0.))),
                      ('bilateral', replace(good, moving_contact=False)),
                      ('linear_speed', replace(good, linear_speed=.026)),
                      ('angular_speed', replace(good, angular_speed=.51))]:
        assert not result([bad] * 6)[-1]['success']
        checks[name + '_negative'] = True
    assert not result([replace(good, table_contact=True)] * 6)[-1]['success']
    assert result([good] + [replace(good, table_contact=True)] * 4)[-1]['success']
    checks['historical_off_table_latch_preserved'] = True
    assert not result([good] * 4 + [replace(good, moving_contact=False)] + [good] * 4)[-1]['success']
    checks['interruption_restarts_streak'] = True
    assert not result([replace(good, linear_speed=float('nan'))] * 5)[-1]['success']
    checks['nonfinite_rejected'] = True
    # The original baseline guard forbids analytical corrections; preserve original text.
    assert "self.config['mode'] != 'baseline'" in feedback_source
    assert "np.asarray(proposed, dtype=float).copy()" in feedback_source
    assert "ident['action_transform'] += '; bounded analytical" in eval_source
    checks['baseline_metadata_discrepancy_resolved_by_frozen_guard_and_trace_equality'] = True
    goals = []
    for row in rows:
        ep = ROOT / row['parent_episode']
        receipt = json.loads((ep / 'episode.json').read_text())
        raw_goal = np.array(receipt['initial_state']['state']['goal'][:2], dtype=np.float32)
        with np.load(ep / 'trace.npz', allow_pickle=False) as trace:
            np.testing.assert_array_equal(raw_goal, trace['goal_pose'][0, :2].astype(np.float32))
            np.testing.assert_array_equal(trace['action'], trace['proposed_action'])
            assert not trace['feedback_override'].any()
        token = (raw_goal - np.array([.23, .005], dtype=np.float32)) / np.array([.06, .085], dtype=np.float32)
        goals.append({'model_seed': int(row['model_seed']), 'root': int(row['root']),
                      'visible_goal_model_xy': receipt['initial_state']['state']['goal'][:2],
                      'goal_input_float32': raw_goal.tolist(), 'normalized_goal_token_float32': token.tolist()})
    assert '"center": (0.23, 0.005), "scale": (0.06, 0.085)' in dataset_source
    checks['all20_original_goal_tokens_concrete_and_paired'] = True
    checks['same_scene_xml_bytes_except_success_tracker_task'] = True
    result = {'stage': 'B2-1', 'status': 'STATIC_CONTRACT_PASS_RUNTIME_NOT_IMPLEMENTED',
              'native_qualified': False, 'checks': checks, 'checks_passed': len(checks),
              'scene_xml_sha256': hashlib.sha256(scene_lift.encode()).hexdigest(),
              'original_task': place.to_dict(), 'derived_task': lift.to_dict(),
              'goal_position_v1': {'center': [.23, .005], 'scale': [.06, .085], 'source': 'original reset visible goal; retain concrete float32 values', 'values': goals},
              'action': {'shape': [4], 'range': [-1, 1], 'xyz_max_delta_m': .008, 'positive_gripper': 'closed', 'control_hz': 10, 'physics_substeps_per_control': 50},
              'implementation_gaps': ['Existing evaluate() reads task_spec from the CubePlace checkpoint and has no B2-only endpoint configuration.',
                                      'No exact B2 BAT/CLI/read-only TUI/pause-resume owner entry exists yet.',
                                      'Success-before-termination native synchronized prefix equivalence NOT_RUN; source equivalence is not native verification.'],
              'actual_cost': {'new_scientific_controls': 0, 'new_native_resets': 0, 'new_physics_steps': 0, 'new_renders': 0},
              'limits': 'Original frozen Truth convention preserved; no independent proof of MuJoCo cache/time synchrony, model capability or independent root exposure.',
              'next_execution': 'Implement isolated B2 endpoint/configuration and controls, review affected code, then only bounded qualified native tests or formal scope decided by web planner.'}
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    with (REPORT / 'B2_1_CPU_QUALIFICATION.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: result[k] for k in ('stage', 'status', 'checks_passed', 'implementation_gaps')}, indent=2))


if __name__ == '__main__':
    main()
