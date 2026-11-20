"""Freeze the G05R2 aligned-KD identity.

One method change on top of the repaired serving contract, registered so it cannot
be tuned after a result: the DISTILLED arm supervises only the executed six lanes,
mapped by the registered teacher slice. Writes

* ``reports/deployment_direction_20261004/G05R2_PROTOCOL.json``
* ``reports/deployment_direction_20261004/rev_000/ALIGNED_IDENTITY_RECORD.json``
  (source closure, the repair identity it builds on, the single-factor diff, the
  pilot gate, git state)

Nothing here launches anything: this is a freeze, and both ``execution_enabled``
flags stay false.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

RESULTS_DIR = ROOT / 'reports/deployment_direction_20261004'
REPAIR_PROTOCOL = RESULTS_DIR / 'G05R_PROTOCOL.json'
TOOL = 'research/deployment_efficiency/g05r2_freeze.py'


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def git(*args):
    try:
        return subprocess.run(['git', *args], cwd=str(ROOT), capture_output=True,
                              text=True, check=False).stdout.strip()
    except OSError:
        return None


def run(argv=None):
    from research.deployment_efficiency import g05_protocol as protocol_mod
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--created-utc', default=None)
    parser.add_argument('--lambda-kd', type=float,
                        default=protocol_mod.ALIGNED_KD_LAMBDA_DEFAULT)
    parser.add_argument('--out-dir', default=str(RESULTS_DIR))
    args = parser.parse_args(argv)
    created = args.created_utc or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out_dir = Path(args.out_dir)

    repair = protocol_mod.load_protocol(REPAIR_PROTOCOL) if REPAIR_PROTOCOL.is_file() else None
    if repair is None:
        raise SystemExit(f'the repair identity is missing at {REPAIR_PROTOCOL}; freeze it '
                         'first: the aligned identity builds on it')
    protocol = protocol_mod.build_g05r2_protocol(created_utc=created,
                                                lambda_kd=args.lambda_kd)
    digest = protocol_mod.protocol_digest(protocol)
    protocol_path = out_dir / 'G05R2_PROTOCOL.json'
    protocol_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + '\n',
                            encoding='utf-8')

    repair_digest = protocol_mod.protocol_digest(repair)
    # Every top-level difference against the repair identity must be explainable.
    # An unexplained one is a registration error, so the freeze fails closed and
    # forces the change to be reviewed instead of shipped inside a "single factor".
    explained = {
        'protocol_id': 'the identity name',
        'protocol_version': 'the identity version',
        'created_utc': 'a new identity is built at a new time',
        'freshness': 'gates_frozen_utc records this freeze',
        'evaluation': 'this round gets a fresh disjoint reset window and drops the repair '
                      "round's forensic before/after block",
        'seed_policy': 'the window the repair round consumes is registered as used',
        'budget': 'phase caps for this identity',
        'prohibitions': 'additional registered prohibitions',
        'notes': 'identity notes',
        'served_cache': 'the executed-lane target cache the aligned arm consumes',
        'pilot': 'the four-evidence clearance gate',
        'training': 'THE single factor: training.arms.DISTILLED.loss',
    }
    diff_keys = []
    for key in sorted(set(protocol) | set(repair)):
        if key == 'source_closure':
            continue
        if repair.get(key) != protocol.get(key):
            diff_keys.append(key)
    unexplained = [key for key in diff_keys if key not in explained]
    if unexplained:
        raise SystemExit(f'the aligned identity differs from the repair identity in '
                         f'unexplained top-level fields: {unexplained}; every difference '
                         'must be registered before this identity is frozen')
    record = {
        'schema': 'g05r2-aligned-identity-record-v1',
        'created_utc': created,
        'protocol_id': protocol['protocol_id'],
        'protocol_version': protocol['protocol_version'],
        'protocol_digest': digest,
        'protocol_path': str(protocol_path.relative_to(ROOT).as_posix()),
        'builds_on': {'protocol_id': repair['protocol_id'], 'digest': repair_digest,
                      'path': str(REPAIR_PROTOCOL.relative_to(ROOT).as_posix())},
        'single_factor': {
            'changed': 'training.arms.DISTILLED.loss',
            'from': repair['training']['arms']['DISTILLED'],
            'to': protocol['training']['arms']['DISTILLED'],
            'unchanged': 'architecture, data binding, optimizer, schedule, seeds, gates, '
                         'thresholds, conditions, success predicate and the serving '
                         'contract are byte-identical to the repair identity',
        },
        'top_level_diff_keys': diff_keys,
        'explained_diff_keys': {key: explained[key] for key in diff_keys},
        'unexplained_diff_keys': unexplained,
        'pilot_gate': protocol['pilot'],
        'served_cache': protocol['served_cache'],
        'slices': {'teacher': list(protocol_mod.serving_slice_teacher(protocol)),
                   'student': list(protocol_mod.serving_slice_student(protocol))},
        'source_closure': protocol['source_closure'],
        'git': {'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
                'commit': git('rev-parse', 'HEAD'),
                'dirty': bool(git('status', '--porcelain'))},
        'tool': {'path': TOOL, 'sha256': sha256_file(ROOT / TOOL)},
        'notes': [
            'the aligned arm consumes SERVED_TARGETS.npy only; the KD loss refuses a raw '
            'horizon target, so the pre-repair defect cannot be re-expressed',
            'lambda_kd is pre-registered here and may not be tuned against results',
            'a second seed and the full budget stay locked until the pilot clearance '
            'receipt exists',
        ],
    }
    rev0 = out_dir / 'rev_000'
    rev0.mkdir(parents=True, exist_ok=True)
    record_path = rev0 / 'ALIGNED_IDENTITY_RECORD.json'
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')
    print(json.dumps({'protocol': str(protocol_path), 'digest': digest,
                      'top_level_diff_keys': diff_keys,
                      'record': str(record_path)}, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(run())
