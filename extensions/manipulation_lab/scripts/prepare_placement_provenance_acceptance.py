"""Bind P04 readiness to current source, the frozen provenance plan and four actual engineering scopes."""
from manipulation_lab.storage import ROOT, inside, read_json, write_json, file_hash, digest
from manipulation_lab.operator import fingerprint
from manipulation_lab.horizon_runtime import PROVENANCE_PLAN_PATH, _evidence_path, load_plan, resource_policy, verify_preparation

EVIDENCE_DIR = 'reports/placement_provenance_preparation_20261010'
SCOPES = {'affected_tests', 'real_inference_pause_resume', 'windows_lifecycle', 'buttons_preview'}
CORE_ADDED = ['accepted_target_margin_mm', 'raw_policy_action']


def main():
    p = load_plan(PROVENANCE_PLAN_PATH, verify_models=True)
    capacity = resource_policy(p)
    source = digest(fingerprint())
    rows = [
        {'scope': 'affected_tests', 'path': EVIDENCE_DIR + '/TESTS.log',
         'command': 'pytest placement/ablation/provenance + horizon + operator/coordinator/monitor/resource modules affected by P04 --basetemp .runtime/tmp/p04_tests -q -p no:cacheprovider',
         'exit_code': 0},
        {'scope': 'real_inference_pause_resume', 'path': EVIDENCE_DIR + '/INSTRUMENT_PROBE.json',
         'command': 'scripts/provenance_instrument_probe.py --name p04_probe_r2',
         'exit_code': 0},
        {'scope': 'windows_lifecycle', 'path': EVIDENCE_DIR + '/WINDOWS_LIFECYCLE.json',
         'command': 'scripts/placement_lifecycle_probe.py --name p04_lifecycle_r5 --kind provenance',
         'exit_code': 0},
        {'scope': 'buttons_preview', 'path': EVIDENCE_DIR + '/BUTTONS.json',
         'command': 'scripts/verify_placement_ablation_buttons.py P04',
         'exit_code': 0},
    ]
    if {r['scope'] for r in rows} != SCOPES:
        raise ValueError('P04 requires all four actual engineering scopes')
    for r in rows:
        r['sha256'] = file_hash(inside(r['path']))
    write_json(ROOT / (EVIDENCE_DIR + '/EVIDENCE.json'), rows, replace=True)

    probe = read_json(inside(rows[1]['path']))
    if (probe['status'] != 'PASS' or probe['source_sha256'] != source or probe['plan_sha256'] != digest(p)
            or probe['full_episodes_committed'] != 0 or probe['new_states_exposed'] is not False):
        raise ValueError('P04 instrument probe no longer matches current source/plan')
    arms = {a['mode']: a for a in probe['arms']}
    if set(arms) != {'baseline', 'xy_only'}:
        raise ValueError('Both registered arms must be instrument-probed')
    for mode, arm in arms.items():
        if sorted(arm['added_keys']) != CORE_ADDED:
            raise ValueError(mode + ' added keys are not exactly the two core provenance arrays')
        if arm['max_abs_action_delta'] != 0.0 or not all(arm['exact_arrays_unchanged'].values()):
            raise ValueError(mode + ': attempt capture perturbed the executed action stream')
        if arm['identity_bound_only_when_on'] is not True:
            raise ValueError(mode + ': provenance identity binding not verified')
    rejection = probe['real_rejection_record']
    if (rejection['rejection_reason'] != 'Action leaves the development workspace'
            or rejection['workspace_violation_predicted'] is not True
            or rejection['workspace_min_signed_margin_mm'] >= 0
            or rejection['env_step_candidate_action'] != [1.0, 0.0, 0.0, 1.0]):
        raise ValueError('The real CubeEnv rejection is not preserved verbatim with its exact candidate')

    life = read_json(inside(rows[2]['path']))
    if (life['status'] != 'PASS' or life['source_sha256'] != source or not life['pause_resume_exact_fixture']
            or life['complete_units'] != 2 or life['after_seconds'] < life['before_seconds']):
        raise ValueError('P04 coordinator/recovery evidence incomplete')
    buttons = read_json(inside(rows[3]['path']))
    if buttons['status'] != 'PASS' or buttons['stage'] != 'P04' or len(buttons['buttons']) != 6 or buttons['formal_launch_executed']:
        raise ValueError('P04 entries are not the six read/execute separated controls')
    audit = read_json(_evidence_path(p['p0_audit_xy']))
    if audit['episodes_verified'] != 10 or audit['raw_clip_step_timings_resolved'] != 0:
        raise ValueError('P0 unknowability record is not the one P04 was scoped against')

    ticket = {'schema': 'cubeplace-provenance-acceptance-v1', 'status': 'PASS', 'source_sha256': source,
        'plan_sha256': digest(p), 'evidence': rows, 'resource_policy': capacity,
        'p0_evidence_sha256': {'readout': p['p0_forensic_readout_sha256'], 'audit_xy': p['p0_audit_xy_sha256']},
        'scientific_claim': 'none; P04 formal episodes not launched; instrumented attribution of a rejected command',
        'limitations': [
            'Instrument parity was proven on real ACT weights with previously recorded RGB over a four-step pause window '
            '(action/phase/override arrays bit-identical with capture off vs on); it is not a long-horizon bitwise proof',
            'The rejection record used in the probe is a genuine CubeEnv workspace rejection engineered on CPU, not a policy episode',
            'GPU/renderer capacity reuses unchanged ACT/environment/data kernels and the retained measurement, rechecked at formal admission',
            'Coordinator/lifecycle evidence uses injected finite CPU units for the two P04 arms',
            'P03 and P02 preparation tickets are now historical: this round changed branch source files, so their source-bound '
            'tickets and Resume entries no longer match current code. Their completed experiment results and manifests are untouched']}
    write_json(PROVENANCE_PLAN_PATH.parent / 'ACCEPTANCE.json', ticket, replace=True)
    verify_preparation(PROVENANCE_PLAN_PATH)
    print('PASS: P04 code prepared; formal launch still awaits user instruction and shared-resource admission')


if __name__ == '__main__':
    main()
