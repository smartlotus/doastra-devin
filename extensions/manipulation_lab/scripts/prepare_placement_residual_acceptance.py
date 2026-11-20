"""Bind P2 readiness to current source, the frozen residual plan and four actual engineering scopes.

The ticket is minted last, after every source and entry edit has landed, because it is bound to
`digest(fingerprint())`: minting earlier and then touching src or scripts/*.ps1 would leave a ticket that no
longer describes the code that would run.
"""
from manipulation_lab.horizon_runtime import RESIDUAL_PLAN_PATH, load_plan, resource_policy, verify_preparation
from manipulation_lab.operator import fingerprint
from manipulation_lab.storage import ROOT, digest, file_hash, inside, read_json, write_json
from manipulation_lab.terminal_residual import FEATURE_NAMES, PERMITTED_FEATURES

EVIDENCE_DIR = 'reports/placement_residual_preparation_20261011'
SCOPES = {'affected_tests', 'real_inference_pause_resume', 'windows_lifecycle', 'buttons_preview'}


def main():
    p = load_plan(RESIDUAL_PLAN_PATH, verify_models=True)
    capacity = resource_policy(p)
    source = digest(fingerprint())
    rows = [
        {'scope': 'affected_tests', 'path': EVIDENCE_DIR + '/TESTS.log',
         'command': 'PYTHONPATH=src .venv-train/Scripts/python.exe -m pytest <residual + placement + provenance + horizon + operator/coordinator/monitor/resource modules affected by P2> -p no:cacheprovider --basetemp .runtime/tmp/p2_tests -q',
         'exit_code': 0},
        {'scope': 'real_inference_pause_resume', 'path': EVIDENCE_DIR + '/INSTRUMENT_PROBE.json',
         'command': 'PYTHONPATH=src .venv-train/Scripts/python.exe scripts/residual_instrument_probe.py',
         'exit_code': 0},
        {'scope': 'windows_lifecycle', 'path': EVIDENCE_DIR + '/WINDOWS_LIFECYCLE.json',
         'command': 'PYTHONPATH=src .venv-train/Scripts/python.exe scripts/placement_lifecycle_probe.py --name p2_lifecycle_r2 --kind residual',
         'exit_code': 0},
        {'scope': 'buttons_preview', 'path': EVIDENCE_DIR + '/BUTTONS.json',
         'command': 'PYTHONPATH=src .venv-train/Scripts/python.exe scripts/verify_placement_ablation_buttons.py P2',
         'exit_code': 0}]
    if {r['scope'] for r in rows} != SCOPES:
        raise ValueError('P2 requires all four actual engineering scopes')
    for r in rows:
        r['sha256'] = file_hash(inside(r['path']))
    write_json(ROOT / (EVIDENCE_DIR + '/EVIDENCE.json'), rows, replace=True)

    probe = read_json(inside(rows[1]['path']))
    if probe['scope'] != 'cpu_head_training_and_supervisor_replay' or probe['no_closed_loop_episodes_run'] is not True:
        raise ValueError('P2 probe is not the CPU head-training rehearsal')
    if probe['training_complete'] is not True or probe['updates_measured'] < 1:
        raise ValueError('the head training stage never completed under the probe')
    if probe['resume_returns_committed_run'] is not True:
        raise ValueError('resume does not return the committed head run')
    if probe['head_transparent_at_initialisation'] is not True:
        raise ValueError('the head output layer is not zero-initialised, so a null result would be perturbation')
    if probe['budget_charges_identity_freeze'] is not True:
        raise ValueError('identity freeze escapes the budget session')
    if probe['permitted_features'] != list(PERMITTED_FEATURES) or probe['feature_names'] != list(FEATURE_NAMES):
        raise ValueError('the probe measured a different feature contract than the plan freezes')
    if probe['feature_audit_refuses_privileged'] is not True or len(probe['profile_refusals_observed']) < 2:
        raise ValueError('privilege or profile refusals were not observed')
    replay = {row['seed']: row for row in probe['supervisor_replay_of_captured_rejections']}
    if set(replay) != {918003, 918004}:
        raise ValueError('the probe must replay both rejections P04 captured')
    for row in replay.values():
        if not (row['raw_margin_mm'] < 0 < row['supervised_margin_mm']):
            raise ValueError('supervision does not convert the captured rejection into an accepted target')
        if row['gripper_untouched'] is not True or abs(row['required_delta_z']) > p['residual']['delta_max']:
            raise ValueError('the required repair exceeds the frozen bound or touches the gripper')
    if probe['registered_updates'] != p['training']['updates'] or not probe['fit_within_cap']:
        raise ValueError('the frozen update count is not the one the measured budget supports')
    if probe['registered_updates'] * probe['per_update_seconds_cpu'] > p['training']['max_seconds']:
        raise ValueError('frozen cap does not cover the measured per-update cost')

    life = read_json(inside(rows[2]['path']))
    if (life['status'] != 'PASS' or life['source_sha256'] != source or not life['pause_resume_exact_fixture']
            or life['complete_units'] != 2 or life['after_seconds'] < life['before_seconds']
            or life['unit_kinds_observed_in_order'][0] != 'residual_training'):
        raise ValueError('P2 coordinator/recovery evidence is incomplete or does not dispatch the head unit first')
    buttons = read_json(inside(rows[3]['path']))
    if buttons['status'] != 'PASS' or buttons['stage'] != 'P2' or len(buttons['buttons']) != 6 or buttons['formal_launch_executed']:
        raise ValueError('P2 entries are not the six read/execute separated controls')

    ticket = {'schema': 'cubeplace-residual-acceptance-v1', 'status': 'PASS', 'source_sha256': source,
              'plan_sha256': digest(p), 'evidence': rows, 'resource_policy': capacity,
              'budget_basis': {'per_update_seconds_cpu': probe['per_update_seconds_cpu'],
                               'registered_updates': probe['registered_updates'],
                               'cap_seconds': p['training']['max_seconds'],
                               'one_off_setup_seconds_cpu': probe['one_off_setup_seconds_cpu']},
              'scientific_claim': 'none; P2 formal episodes not launched; the head stage has never run a closed loop',
              'limitations': [
                  'Head training was rehearsed on CPU with 3 updates against the real frozen checkpoint; the launch runs '
                  '1000 updates on CUDA, so per-update seconds are a CPU measurement and not a bitwise GPU claim',
                  'The supervision target is evaluated only against the two rejections P04 captured; that proves the guard '
                  'arithmetic, not student capability',
                  'Coordinator/lifecycle evidence uses injected finite CPU units, so it proves dispatch/pause/resume/budget '
                  'behaviour for a head unit, not the head result itself',
                  'No episode with the residual attached has ever been executed: the closed-loop arm is unmeasured until the '
                  'user authorises the launch',
                  'P03/P04 preparation tickets are now historical: this round changed branch src and scripts/run.ps1, so their '
                  'source-bound tickets and Resume entries no longer match current code. Their completed results, manifests and '
                  'run identities are untouched and still hash-verified'],
              'further_budget_authorised': False}
    write_json(RESIDUAL_PLAN_PATH.parent / 'ACCEPTANCE.json', ticket, replace=True)
    verify_preparation(RESIDUAL_PLAN_PATH)
    print('PASS: P2 code and entries prepared; formal launch still awaits user instruction and shared-resource admission')


if __name__ == '__main__':
    main()
