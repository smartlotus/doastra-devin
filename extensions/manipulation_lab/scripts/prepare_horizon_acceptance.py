"""Assemble a source-bound H01 preparation ticket from actual retained checks."""
import argparse
import json

from manipulation_lab.storage import ROOT, inside, read_json, write_json, digest, file_hash
from manipulation_lab.operator import fingerprint
from manipulation_lab.horizon_runtime import load_plan, resource_policy, verify_preparation

SCOPES = {'affected_tests', 'real_inference_pause_resume', 'windows_lifecycle', 'buttons_preview'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence-manifest', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    plan = load_plan(verify_models=True)
    policy = resource_policy(plan)
    rows = read_json(inside(args.evidence_manifest))
    if len(rows) != len(SCOPES) or {r.get('scope') for r in rows} != SCOPES:
        raise ValueError('Exactly four actual verification scopes are required')
    for row in rows:
        if row.get('exit_code') != 0 or not row.get('command') or file_hash(inside(row['path'])) != row['sha256']:
            raise ValueError('Missing, failed or changed verification evidence')
    real = read_json(inside(next(r['path'] for r in rows if r['scope'] == 'real_inference_pause_resume')))
    if (real['status'] != 'PASS' or real['source_sha256'] != digest(fingerprint())
            or real['plan_sha256'] != digest(plan) or real['full_episodes_committed'] != 0
            or real['new_H01_states_exposed'] or {r['horizon'] for r in real['results']} != {1, 4}
            or not all(r['short_replay_equivalent_within_tolerance'] for r in real['results'])):
        raise ValueError('Real inference/replay evidence does not cover the prepared execution source')
    lifecycle = read_json(inside(next(r['path'] for r in rows if r['scope'] == 'windows_lifecycle')))
    if lifecycle['status'] != 'PASS' or not all(lifecycle[k] for k in ('launcher_exited_before_worker', 'observer_Q_closed_and_reopened', 'unrelated_CPU_process_completed')):
        raise ValueError('Actual Windows lifecycle evidence is incomplete')
    ticket = {'schema': 'cubeplace-horizon-acceptance-v1', 'status': 'PASS',
        'source_sha256': digest(fingerprint()), 'plan_sha256': digest(plan), 'evidence': rows,
        'resource_policy': policy, 'scientific_claim': 'none; engineering readiness only; formal H01 not executed',
        'limitations': ['real replay check covers four steps on one exposed state, not bitwise or long-horizon identity',
                       'Windows independent spawn measured with a finite CPU worker; execution graph and result export also checked with isolated fixtures',
                       'GPU capacity uses unchanged-kernel retained ACT+renderer measurement; actual admission repeats at execution']}
    if args.execute:
        write_json(ROOT / 'configs/cubeplace_horizon_20261009/ACCEPTANCE.json', ticket)
        verify_preparation()
        print('PASS: H01 code prepared; waiting for a new user launch instruction.')
    else:
        print(json.dumps(ticket, indent=2))


if __name__ == '__main__':
    main()
