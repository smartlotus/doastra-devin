"""Bind P02 readiness to current source, plan and actual scoped engineering evidence."""
import argparse
from manipulation_lab.storage import ROOT, inside, read_json, write_json, file_hash, digest
from manipulation_lab.operator import fingerprint
from manipulation_lab.horizon_runtime import PLACEMENT_PLAN_PATH, load_plan, resource_policy, verify_preparation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence-manifest', required=True)
    args = parser.parse_args()
    p = load_plan(PLACEMENT_PLAN_PATH, verify_models=True)
    capacity = resource_policy(p)
    source = digest(fingerprint())
    rows = read_json(inside(args.evidence_manifest))
    if len(rows) != 4 or {r['scope'] for r in rows} != {'affected_tests', 'real_inference_pause_resume', 'windows_lifecycle', 'buttons_preview'}:
        raise ValueError('P02 requires all four actual engineering scopes')
    for r in rows:
        if r['exit_code'] != 0 or not r['command'] or file_hash(inside(r['path'])) != r['sha256']:
            raise ValueError('P02 verification evidence changed/failed')
    real = read_json(inside(next(r['path'] for r in rows if r['scope'] == 'real_inference_pause_resume')))
    if real['status'] != 'PASS' or real['source_sha256'] != source or real['plan_sha256'] != digest(p) or real['full_episodes_committed'] != 0 or real['new_P02_states_exposed']:
        raise ValueError('P02 real engineering scope changed')
    if {r['mode'] for r in real['results']} != {'baseline', 'hold', 'align'} or not all(r['short_replay_equivalent_within_tolerance'] for r in real['results']):
        raise ValueError('Three-condition replay evidence incomplete')
    if {r['mode'] for r in real['real_late_feedback']} != {'hold', 'align'} or not all(r['overrides'] == 2 and r['max_joint_FK_error_m'] < 2e-6 for r in real['real_late_feedback']):
        raise ValueError('Real commanded-carry feedback evidence missing')
    life = read_json(inside(next(r['path'] for r in rows if r['scope'] == 'windows_lifecycle')))
    if life['status'] != 'PASS' or life['source_sha256'] != source or not life['pause_resume_exact_fixture'] or life['complete_units'] != 13 or life['after_seconds'] < life['before_seconds']:
        raise ValueError('P02 independent coordinator/recovery evidence incomplete')
    ticket = {'schema': 'cubeplace-placement-acceptance-v1', 'status': 'PASS', 'source_sha256': source,
        'plan_sha256': digest(p), 'evidence': rows, 'resource_policy': capacity,
        'scientific_claim': 'none; P02 formal episodes not launched; assisted-policy mechanism diagnostic',
        'limitations': ['ACT pause/replay used CPU and previously recorded RGB because the mainline retained an exclusive lock; no new GPU/P02 live-camera episode was launched',
            'GPU/renderer capacity reuses unchanged ACT/environment/data kernels and retained measurement, and is rechecked at formal admission',
            'Actual analytical actions tested on a real CPU held-cube state with an exposed-state expert prelude; not a learned policy result',
            'Coordinator/lifecycle tests use injected finite CPU units; four-step replay is within numeric tolerances, not long-horizon bitwise proof']}
    write_json(PLACEMENT_PLAN_PATH.parent / 'ACCEPTANCE.json', ticket)
    verify_preparation(PLACEMENT_PLAN_PATH)
    print('PASS: P02 code prepared; formal launch still awaits user and shared-resource admission')


if __name__ == '__main__':
    main()
