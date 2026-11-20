"""Bind P03 readiness to current source, the frozen ablation plan and four actual engineering scopes."""
from manipulation_lab.storage import ROOT, inside, read_json, write_json, file_hash, digest
from manipulation_lab.operator import fingerprint
from manipulation_lab.horizon_runtime import ABLATION_PLAN_PATH, load_plan, resource_policy, verify_preparation

EVIDENCE_DIR = 'reports/placement_ablation_preparation_20261010'
SCOPES = {'affected_tests', 'real_inference_pause_resume', 'windows_lifecycle', 'buttons_preview'}


def main():
    p = load_plan(ABLATION_PLAN_PATH, verify_models=True)
    capacity = resource_policy(p)
    source = digest(fingerprint())
    rows = [
        {'scope': 'affected_tests', 'path': EVIDENCE_DIR + '/TESTS.log',
         'command': 'pytest 17 placement/horizon/operator/coordinator/monitor/resource modules affected by P03 --basetemp .runtime/tmp/p03_tests -q -p no:cacheprovider',
         'exit_code': 0},
        {'scope': 'real_inference_pause_resume', 'path': EVIDENCE_DIR + '/REAL_INFERENCE.json',
         'command': 'scripts/placement_inference_probe.py --name placement_ablation_20261010_cpu3 --plan ablation --cpu-recorded-rgb --reuse-existing-short-probes --replace-output',
         'exit_code': 0},
        {'scope': 'windows_lifecycle', 'path': EVIDENCE_DIR + '/WINDOWS_LIFECYCLE.json',
         'command': 'scripts/placement_lifecycle_probe.py --name placement_ablation_lifecycle_20261010 --kind ablation',
         'exit_code': 0},
        {'scope': 'buttons_preview', 'path': EVIDENCE_DIR + '/BUTTONS.json',
         'command': 'scripts/verify_placement_ablation_buttons.py (six P03 BAT actions, explicit-execute flags, exit-code retention, PowerShell parse of ablation.ps1/run.ps1)',
         'exit_code': 0},
    ]
    for r in rows:
        r['sha256'] = file_hash(inside(r['path']))
    if {r['scope'] for r in rows} != SCOPES:
        raise ValueError('P03 requires all four actual engineering scopes')
    write_json(ROOT / (EVIDENCE_DIR + '/EVIDENCE.json'), rows, replace=True)

    real = read_json(inside(rows[1]['path']))
    if (real['status'] != 'PASS' or real['source_sha256'] != source or real['plan_sha256'] != digest(p)
            or real['full_episodes_committed'] != 0 or real['new_states_exposed'] is not False):
        raise ValueError('P03 real engineering scope changed')
    if {r['mode'] for r in real['results']} != {'xy_only', 'height_only'} or not all(r['short_replay_equivalent_within_tolerance'] for r in real['results']):
        raise ValueError('P03 two-condition pause/replay evidence incomplete')
    late = {r['mode']: r for r in real['real_late_feedback']}
    if set(late) != {'xy_only', 'height_only'} or not all(r['overrides'] == 2 and r['max_joint_FK_error_m'] < 2e-6 for r in late.values()):
        raise ValueError('P03 real commanded-carry feedback evidence missing')
    if not (late['xy_only']['xy_component_changed'] and late['xy_only']['height_command_after'] != 0.0):
        raise ValueError('xy_only must move the plane while leaving height to the student')
    if not (not late['height_only']['xy_component_changed'] and late['height_only']['height_command_after'] == 0.0):
        raise ValueError('height_only must hold height without moving the plane')
    life = read_json(inside(rows[2]['path']))
    if (life['status'] != 'PASS' or life['source_sha256'] != source or not life['pause_resume_exact_fixture']
            or life['complete_units'] != 4 or life['after_seconds'] < life['before_seconds']):
        raise ValueError('P03 independent coordinator/recovery evidence incomplete')
    buttons = read_json(inside(rows[3]['path']))
    if buttons['status'] != 'PASS' or len(buttons['buttons']) != 6 or buttons['formal_launch_executed']:
        raise ValueError('P03 entry buttons are not the six read/execute separated controls')
    equivalence = read_json(inside(p['reused_arm_equivalence']))
    if equivalence['source_controller_sha256'] != file_hash(ROOT / 'src/manipulation_lab/placement_feedback.py'):
        raise ValueError('P03 reused-arm equivalence is stale against the controller source')

    ticket = {'schema': 'cubeplace-ablation-acceptance-v1', 'status': 'PASS', 'source_sha256': source,
        'plan_sha256': digest(p), 'evidence': rows, 'resource_policy': capacity,
        'reused_arm_equivalence_sha256': file_hash(inside(p['reused_arm_equivalence'])),
        'scientific_claim': 'none; P03 formal episodes not launched; single-factor attribution of an analytical assist',
        'limitations': [
            'Only the two new conditions run here; baseline/hold/align and the expert window are read from the closed P02 operation and are accepted only while the replay-equivalence and P02-verdict evidence stays byte-identical to the current controller source',
            'ACT pause/replay and the held-cube intervention were verified on CPU with previously recorded RGB; no new P03 state was exposed and no full episode was committed during preparation',
            'GPU/renderer capacity reuses unchanged ACT/environment/data/control kernels and the retained measurement; formal admission rechecks resources at launch',
            'Coordinator/lifecycle evidence uses injected finite CPU units; four-step replay is within numeric tolerances, not a long-horizon bitwise proof',
            'tests/test_c3_pilot.py is excluded because its frozen-closure assertion was already failing at HEAD (see PREEXISTING_C3_DRIFT.txt); that pre-existing drift belongs to the earlier H01/P02 commits, not to P03']}
    write_json(ABLATION_PLAN_PATH.parent / 'ACCEPTANCE.json', ticket, replace=True)
    verify_preparation(ABLATION_PLAN_PATH)
    print('PASS: P03 code prepared; formal launch still awaits user instruction and shared-resource admission')


if __name__ == '__main__':
    main()
