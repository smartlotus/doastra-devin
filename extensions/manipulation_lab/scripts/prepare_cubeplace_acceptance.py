"""Assemble the final preparation ticket from retained engineering evidence only."""
import argparse

from manipulation_lab.storage import ROOT, inside, read_json, file_hash, write_json, digest
from manipulation_lab.cubeplace_schedule import CONFIG_ROOT, schedule
from manipulation_lab.operator import fingerprint
from manipulation_lab.cubeplace_operation import verify_preparation

SCOPES = {'cpu_preparation_tests', 'physical_state', 'windows_lifecycle', 'gpu_resource_measurement', 'canonical_buttons'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evidence-manifest', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if schedule()['resource_policy'] is None:
        raise ValueError('Measured GPU admission policy is missing; final acceptance cannot be assembled')
    rows = read_json(inside(args.evidence_manifest))
    if not isinstance(rows, list) or {r.get('scope') for r in rows} != SCOPES:
        raise ValueError('Evidence must cover exactly the five registered engineering scopes')
    verified = []
    for row in rows:
        if row.get('exit_code') != 0 or not row.get('command'):
            raise ValueError('Every acceptance scope needs its actual successful command')
        evidence = inside(row['evidence'])
        value = file_hash(evidence)
        if value != row['sha256']:
            raise ValueError('Evidence bytes differ from the verified receipt')
        verified.append(dict(row))
    ticket = {'schema': 'cubeplace-preparation-acceptance-v1', 'status': 'PASS',
              'source_fingerprint_sha256': digest(fingerprint()),
              'schedule_sha256': {s: digest(schedule(s)) for s in ('development', 'confirmation')},
              'verification': verified, 'scientific_claim': 'none; engineering preparation only'}
    if not args.execute:
        import json
        print(json.dumps(ticket, indent=2))
        return
    write_json(CONFIG_ROOT / 'PREPARATION_ACCEPTANCE.json', ticket)
    verify_preparation()
    print('Preparation ticket written and verified; experiments still require explicit launch authorization.')


if __name__ == '__main__':
    main()
