"""Mint a per-stage launch authorization from the user's recorded instruction.

One marker per stage, so S2 can never be dispatched on S1's marker and S3 not on S2's.  The verbatim
instruction and its timestamp are copied from the S1 marker rather than retyped, so the authority
text stays byte-identical across the chain.

This writes an authorization record only.  It does not launch, train, collect or evaluate anything,
and the drivers still re-check the digest, the cap, the machine state and the STOP marker at every
dispatch.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER_DIR = ROOT / 'reports' / 'l1_model_master_20261001'
S1_MARKER = MARKER_DIR / 'LAUNCH_AUTHORIZATION_RC0_REPLICATION_V2.json'

STAGES = {
    'S1': ('LAUNCH_AUTHORIZATION_RC0_REPLICATION_V2.json', 'l1-rc0-replication-v2-launch-authorization-v1'),
    'S2': ('LAUNCH_AUTHORIZATION_C_BASE_COMPETENCE_V2.json', 'c-base-competence-v2-launch-authorization-v1'),
    'S3': ('LAUNCH_AUTHORIZATION_M01_METHOD_PILOT_V1.json', 'm01-method-pilot-v1-launch-authorization-v1'),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


#: The chain needs the S3 ticket minted between the freeze and the campaign, and only the frozen
#: bytes know its digest, cap and marker.  `--from-pointer` reads exactly those three from the
#: freeze pointer and its FREEZE.json instead of accepting them as command-line guesses.
S3_POINTER = 'reports/l1_m00_admission_20261001/FREEZE_POINTER.json'
S3_COVERS = [
    'plan 03 section 14 M01: 6 students (3 arms x 2 optimizer seeds) and 30 evaluation cells on one '
    'newly collected paired cohort',
    'the paired expert collection and the tau calibration that precede it, already inside the same cap',
]
S3_EXTRA_LIMITS = [
    'M02 power design and M03 independent confirmation are NOT covered by this marker',
    'the digest comes from the freeze pointer; a marker written before the freeze is void',
]


def from_pointer(pointer_path, stage='S3'):
    """Derive the S3 ticket fields from the frozen config, refusing any drift between the two."""
    path = Path(pointer_path)
    if not path.is_file():
        raise SystemExit(f'{path} is absent; S3 has no freeze to bind a ticket to, so mint nothing')
    pointer = read_json(path)
    for field in ('protocol', 'protocol_digest', 'digest12', 'run_root', 'marker_required'):
        if not pointer.get(field):
            raise SystemExit(f'{path} does not carry {field!r}; it is not a complete freeze pointer')
    freeze_path = Path(pointer['run_root'])
    if not freeze_path.is_absolute():
        freeze_path = ROOT / freeze_path
    freeze_file = freeze_path / 'FREEZE.json' if freeze_path.name != 'FREEZE.json' else freeze_path
    if not freeze_file.is_file():
        raise SystemExit(f'{freeze_file} is absent; the pointer names a freeze that is not on disk')
    record = read_json(freeze_file)
    problems = []
    if record.get('protocol') != pointer['protocol']:
        problems.append(f"the freeze says {record.get('protocol')} and the pointer says "
                        f"{pointer['protocol']}")
    if record.get('protocol_digest') != pointer['protocol_digest']:
        problems.append('protocol_digest differs between the pointer and FREEZE.json')
    if str(record.get('protocol_digest'))[:12] != pointer['digest12']:
        problems.append('digest12 does not match the freeze digest')
    cap = (record.get('config') or {}).get('budget', {}).get('total_active_hours_cap')
    if not isinstance(cap, (int, float)) or cap <= 0:
        problems.append('the frozen config carries no positive total_active_hours_cap')
    if problems:
        raise SystemExit('refusing to mint from a drifting freeze pointer: ' + '; '.join(problems))
    out = Path(pointer['marker_required'])
    if not out.is_absolute():
        out = ROOT / out
    return {
        'stage': stage, 'protocol': pointer['protocol'],
        'digest': pointer['protocol_digest'], 'cap_hours': float(cap),
        'actions': ['full_pilot'], 'covers': list(S3_COVERS),
        'run_hint': str(pointer['run_root']), 'out': str(out),
        'run_field': str(pointer['run_root']).replace('\\', '/'),
        'extra_limits': list(S3_EXTRA_LIMITS),
    }


def already_authorized(fields):
    """A marker that already matches the freeze is a completed step, not an error to halt the chain.

    It is still never rewritten: an existing marker whose digest or cap disagrees is a drift and the
    caller must decide, because minting over it would silently re-authorize a different protocol.
    """
    path = Path(fields['out'])
    if not path.is_file():
        return None
    record = read_json(path)
    problems = []
    if str(record.get('protocol_digest12')) != fields['digest'][:12]:
        problems.append(f"protocol_digest12 {record.get('protocol_digest12')!r} != the frozen "
                        f"{fields['digest'][:12]}")
    if record.get('execution_enabled') is not True:
        problems.append('execution_enabled is not true')
    if not (set(record.get('authorized_actions') or []) & {'full_pilot'}):
        problems.append('authorized_actions does not cover full_pilot')
    if float(record.get('cap_hours') or 0) != fields['cap_hours']:
        problems.append(f"cap_hours {record.get('cap_hours')!r} != the frozen "
                        f"{fields['cap_hours']}")
    if problems:
        raise SystemExit(f'{path} exists and cannot be reused or rewritten: ' + '; '.join(problems))
    return {'written': 'ALREADY_PRESENT', 'stage': fields['stage'], 'marker': str(path),
            'digest12': fields['digest'][:12], 'cap_hours': fields['cap_hours'],
            'authorized_actions': record['authorized_actions']}


def mint(stage, protocol, digest, cap_hours, actions, covers, run_hint, extra_limits=(),
         write=True, out=None, run_field=None):
    if stage == 'S1' and S1_MARKER.is_file():
        raise SystemExit('the S1 marker already exists; a stage marker is never rewritten')
    authority = read_json(S1_MARKER)
    name, schema = STAGES[stage]
    marker = {
        'schema': schema,
        'protocol': protocol,
        'protocol_digest': digest,
        'protocol_digest12': digest[:12] if digest else None,
        'stage': stage,
        'authorized_actions': list(actions),
        'authorized_by_user': authority['authorized_by_user'],
        'instruction_verbatim': authority['instruction_verbatim'],
        'instruction_received_utc': authority['instruction_received_utc'],
        'bound_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'cap_hours': float(cap_hours),
        'budget_provenance': ('cap set from measured cost inputs recorded in the stage protocol; '
                             'the driver re-derives the ledger before every dispatch and refuses '
                             'instead of exceeding it'),
        'covers': list(covers),
        'run_hint': run_hint,
        # drivers may demand the campaign root inside the ticket itself; copy it verbatim when given
        **({'run': run_field} if run_field else {}),
        'execution_enabled': True,
        'scope_limits': [
            'no hardware motion',
            'no budget extension beyond the cap',
            'no deletion of historical evidence to free disk',
            'no reuse of any other stage authorization marker',
            'no re-running or re-tuning of the closed RC0 or RC1 candidates',
            'no seed, lambda, cohort or threshold change after a result exists',
            *extra_limits,
        ],
        'note': ('written by the agent on the user instruction quoted above; every driver re-checks '
                 'action, digest, cap, run identity and machine state at dispatch'),
    }
    path = Path(out) if out else MARKER_DIR / name
    if write:
        if path.exists():
            raise SystemExit(f'{path} exists; a stage marker is never overwritten')
        path.write_text(json.dumps(marker, indent=2, sort_keys=True, ensure_ascii=False) + '\n',
                        encoding='utf-8')
    return {'written': str(path) if write else 'NOT WRITTEN, print-only preview',
            'stage': stage, 'protocol': protocol,
            'digest12': marker['protocol_digest12'], 'cap_hours': marker['cap_hours'],
            'authorized_actions': marker['authorized_actions']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=sorted(STAGES), help='which stage marker to mint')
    parser.add_argument('--protocol')
    parser.add_argument('--digest')
    parser.add_argument('--cap-hours', type=float)
    parser.add_argument('--actions', help='comma separated authorized actions')
    parser.add_argument('--covers', help='comma separated scope lines')
    parser.add_argument('--run-hint', default='')
    parser.add_argument('--from-pointer', nargs='?', default=argparse.SUPPRESS,
                        const=S3_POINTER,
                        help='derive protocol, digest, cap and marker from a freeze pointer '
                             f'(default {S3_POINTER}); idempotent when the marker already matches')
    parser.add_argument('--print-only', action='store_true',
                       help='show the record without writing it')
    parser.add_argument('--out', default=None,
                        help='write the marker to this exact path when the driver names its own')
    parser.add_argument('--run', default=None,
                        help='campaign root to record when the driver requires a run field')
    args = parser.parse_args(argv)
    if 'from_pointer' in args:
        fields = from_pointer(args.from_pointer)
        existing = already_authorized(fields)
        if existing is not None:
            print(json.dumps(existing, indent=2, ensure_ascii=False))
            return 0
        payload = mint(fields['stage'], fields['protocol'], fields['digest'], fields['cap_hours'],
                       fields['actions'], fields['covers'], fields['run_hint'],
                       extra_limits=fields['extra_limits'], write=not args.print_only,
                       out=fields['out'], run_field=fields['run_field'])
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    missing = [name for name, value in (('--stage', args.stage), ('--protocol', args.protocol),
                                        ('--digest', args.digest), ('--cap-hours', args.cap_hours),
                                        ('--actions', args.actions), ('--covers', args.covers))
               if value is None]
    if missing:
        parser.error(f"{' and '.join(missing)} required unless --from-pointer supplies them")
    payload = mint(args.stage, args.protocol, args.digest, args.cap_hours,
                   args.actions.split(','), args.covers.split(','), args.run_hint,
                   write=not args.print_only, out=args.out, run_field=args.run)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
