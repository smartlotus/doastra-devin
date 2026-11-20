"""Freeze P04: instrument exactly one future identity so the rejected command becomes observable.

P0 forensic audit showed the two P03 workspace rejections cannot be attributed from the frozen traces:
only accepted actions were committed, and `clipped_actions` is a timestamp-free total that is just as high
in the eight successful episodes. P04 therefore re-runs two arms on the same ten paired development states
with per-attempt capture turned on, so the exact raw command, the clipped proposal, the post-feedback
candidate, the pre-step control target, the computed candidate target and its real workspace margin, plus
the actual rejection text, are all committed. No new state is claimed as fresh, no training, no success
redefinition, and no change to the controller parameters.
"""
from manipulation_lab.storage import ROOT, PROJECT, inside, read_json, write_json, file_hash, digest
from manipulation_lab.horizon_runtime import ABLATION_PLAN_PATH
from manipulation_lab.placement_feedback import DEFAULTS

ABLATION_OPERATION = ROOT / '.runtime/control/operations/20261010_163715_ablation_b46149b3'
OUTPUT = ROOT / 'configs/cubeplace_provenance_20261010/PLAN.json'
READOUT = PROJECT / 'reports/20261010_action_evidence/P0_FORENSIC_READOUT.md'
AUDIT_XY = PROJECT / 'reports/20261010_action_evidence/P03_B102_XY.json'
ARMS = {'baseline': '原策略（仅仪表）', 'xy_only': '平面纠偏（仅仪表）'}


def main():
    if OUTPUT.exists():
        envelope = read_json(OUTPUT)
        if digest(envelope['payload']) != envelope['sha256']:
            raise ValueError('Existing P04 plan changed')
        print('Existing P04 plan retained')
        return
    old = read_json(ABLATION_PLAN_PATH)['payload']
    if read_json(ABLATION_OPERATION / 'state.json')['status'] != 'COMPLETE':
        raise ValueError('P04 must follow the completed P03')
    p03 = read_json(ABLATION_OPERATION / 'results/RESULTS.json')
    if p03['attribution'] != 'XY_DOMINANT' or not p03['complete']:
        raise ValueError('P04 is only meaningful after the P03 single-factor verdict')
    if read_json(AUDIT_XY)['episodes_verified'] != 10 or read_json(AUDIT_XY)['raw_clip_step_timings_resolved'] != 0:
        raise ValueError('P0 audit evidence is not the completed unknowability record')
    if not str(read_json(AUDIT_XY)['schema']).startswith('doastra-cubeplace-action-observability'):
        raise ValueError('P0 audit came from a different instrument schema')

    model = next(m for m in old['models'] if m['arm'] == 'B' and m['seed'] == 886102)
    p03_units = {u['id']: u for u in [*old['units'], *old.get('reference_units', [])]}
    units = []
    for mode, label in ARMS.items():
        source = p03_units[f'B_886102_{mode}']
        units.append({'id': f'B_886102_{mode}', 'model': 'B_886102', 'label': f'B_886102 / {label}', 'kind': 'evaluation',
            'execution_steps': 4, 'episode_cap': 10, 'active_cap_seconds': 240, 'feedback': dict(source['feedback']),
            'attempt_provenance': True, 'run': f'runs/evaluation/cubeplace_provenance_20261010_B_886102_{mode}'})
    for unit in units:
        recorded = p03['rates'][f"B_886102_{unit['feedback']['mode']}"]
        unit['parity_reference'] = {'p03_successes': recorded['successes'], 'p03_overridden_actions': recorded['overridden_actions'],
                                    'p03_unit': f"B_886102_{unit['feedback']['mode']}"}

    p = {'schema': 'cubeplace-provenance-plan-v1', 'protocol': 'P04_ATTEMPT_PROVENANCE_V1',
        'title': 'CubePlace P04 越界动作取证身份', 'stage_label': 'P04',
        'operation_kind': 'cubeplace_provenance', 'selection_file': 'provenance_selected.json',
        'models': [model], 'task_spec': old['task_spec'], 'environment_sha256': old['environment_sha256'],
        'initial_states': old['initial_states'], 'units': units,
        'episode_cap': 20, 'active_cap_seconds': 720, 'bootstrap_seed': old['bootstrap_seed'],
        'new_training_updates': 0, 'additional_expert_training_data': 0, 'automatic_additional_budget': False,
        'launch_disk_free_bytes': 5 * 1024**3, 'disk_floor_bytes': 256 * 1024**2, 'gpu_capacity': old['gpu_capacity'],
        'closed_P03_operation': str(ABLATION_OPERATION),
        'closed_P03_results_manifest_sha256': file_hash(ABLATION_OPERATION / 'results/RESULTS_MANIFEST.json'),
        'p0_forensic_readout': str(READOUT), 'p0_forensic_readout_sha256': file_hash(READOUT),
        'p0_audit_xy': str(AUDIT_XY), 'p0_audit_xy_sha256': file_hash(AUDIT_XY),
        'purpose': 'Make the previously unobservable variable observable: which command actually left the '
                   'development workspace, and whether it was the student raw command, the clipped proposal, '
                   'or the assisted candidate.',
        'primary': 'Per-attempt provenance census over both arms: rejections attributed to assistant-produced, '
                   'student-produced, both, or not reproduced; plus success parity against the recorded P03 arms',
        'decision_table': {
            'ASSISTANT_PRODUCED': 'at least one rejected step whose post-clip pre-feedback candidate target was inside the box '
                                  'while the post-feedback candidate target was outside it',
            'STUDENT_PRODUCED': 'at least one rejected step whose own post-clip pre-feedback candidate target was already outside the box',
            'BOTH_PRESENT': 'both patterns occur across the 20 episodes',
            'NO_REJECTION': 'no rejection captured in either arm, so the P03 mechanism did not reproduce under identical inputs; '
                            'this forbids any causal claim and must be reported as non-replication, not as a fixed defect'},
        'parity_requirement': 'Same frozen checkpoint, same ten paired states, same task spec, same controller parameters; '
                              'the only permitted difference is the opt-in attempt capture. A success-count difference is '
                              'reported as non-replication and may not be re-labelled as an improvement or regression claim',
        'controller_scope': 'Student plus bounded analytical assistance; joints/FK and the existing reset goal only; '
                            'no object/contact/success truth enters the controller; not a learned method or confirmation',
        'not_a_success_redefinition': 'policy_failure, termination semantics, tolerances and the 18 mm success rule are unchanged'}
    assert sum(u['active_cap_seconds'] for u in units) == 480 and 480 < p['active_cap_seconds']
    assert sum(u['episode_cap'] for u in units) == 20
    assert all(u['attempt_provenance'] is True for u in units)
    write_json(OUTPUT, {'payload': p, 'sha256': digest(p)})
    print('P04 prepared: B_886102 baseline+xy_only with attempt capture, 20 episodes, 12 active minutes, no training')


if __name__ == '__main__':
    main()
