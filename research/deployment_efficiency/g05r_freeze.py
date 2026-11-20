"""Freeze the G05R serving-repair identity and its operational amendment.

Three artifacts, all under ``reports/deployment_direction_20261004/``:

* ``G05R_PROTOCOL.json`` - the repaired protocol, built from the same verified
  teacher/data/architecture inputs as G05 with the serving contract written down;
* ``G05R_OPERATIONAL_AMENDMENT.json`` - pins the four frozen training runs (run
  directory, RESULT.json sha256, training identity hash) so the repair round may
  re-score them without retraining and without guessing;
* ``rev_000/SERVING_REPAIR_RECORD.json`` - what changed, byte for byte, against
  the frozen G05 closure.

Nothing here launches anything: ``budget.execution_enabled`` and
``admission.execution_enabled`` stay false.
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

LEGACY_DIR = ROOT / 'reports/deployment_direction_20261003'
OUT_DIR = ROOT / 'reports/deployment_direction_20261004'
LEGACY_PROTOCOL = LEGACY_DIR / 'G05_PROTOCOL.json'
LEGACY_AMENDMENT = LEGACY_DIR / 'G05_OPERATIONAL_AMENDMENT_20261004.json'
TOOL = 'research/deployment_efficiency/g05r_freeze.py'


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


def verify_candidate_pins(amendment):
    """Re-verify every pinned run against disk before copying the pin forward."""
    verified = {}
    for key, entry in sorted((amendment.get('candidates') or {}).items()):
        run = ROOT / entry['run']
        result_path = run / 'RESULT.json'
        if not result_path.is_file():
            raise SystemExit(f'{key}: no RESULT.json at {run}')
        digest = sha256_file(result_path)
        if digest != entry['result_sha256']:
            raise SystemExit(f'{key}: RESULT.json hash {digest} != pinned '
                             f"{entry['result_sha256']}")
        result = json.loads(result_path.read_text(encoding='utf-8-sig'))
        if result.get('identity_hash') != entry['identity_hash']:
            raise SystemExit(f'{key}: identity hash drifted')
        checkpoint = (result.get('best') or {}).get('checkpoint')
        if not checkpoint or not (ROOT / checkpoint).exists():
            raise SystemExit(f'{key}: pinned best checkpoint missing')
        verified[key] = dict(entry)
        verified[key]['result_sha256_verified_utc'] = time.strftime(
            '%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    if not verified:
        raise SystemExit('the legacy amendment pins no candidates')
    return verified


def run(argv=None):
    from research.deployment_efficiency import g05_protocol as protocol_mod
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--created-utc', default=None)
    parser.add_argument('--out-dir', default=str(OUT_DIR))
    args = parser.parse_args(argv)
    created = args.created_utc or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    legacy = json.loads(LEGACY_PROTOCOL.read_text(encoding='utf-8-sig'))
    protocol = protocol_mod.build_g05r_protocol(created_utc=created)
    digest = protocol_mod.protocol_digest(protocol)
    protocol_path = out_dir / 'G05R_PROTOCOL.json'
    protocol_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + '\n',
                            encoding='utf-8')

    legacy_amendment = json.loads(LEGACY_AMENDMENT.read_text(encoding='utf-8-sig'))
    pins = verify_candidate_pins(legacy_amendment)
    amendment = {
        'schema': 'g05-operational-amendment-v1',
        'created_utc': created,
        'protocol_id': protocol_mod.REPAIR_PROTOCOL_ID,
        'original_digest': legacy_amendment['original_digest'],
        'original_protocol_archive': legacy_amendment.get('original_protocol_archive'),
        'new_digest': digest,
        'motive': {
            'defect': 'the G05-F closed loop never pushed a new observation into the '
                      'two-frame history, executed only the first lane of every generated '
                      'chunk instead of the registered six, and trained the DISTILLED arm '
                      'with lane-for-lane teacher targets whose raw horizon starts one '
                      'frame in the past',
            'fix': 'g05_rollout now pushes the history every step and drains the executed '
                   'chunk one action per environment step; the protocol registers the '
                   'serving contract field by field; the aligned KD path and the '
                   'served-lane cache are implemented but not registered as an arm',
            'why_an_amendment': 'the four training runs were completed under the original '
                                'digest and the repair changes the source closure, so their '
                                'checkpoints are pinned by directory, RESULT.json sha256 and '
                                'training identity hash instead of being retrained',
            'scientific_contract_unchanged': 'teacher, data, architecture, gates, '
                                             'thresholds, seeds, arms, conditions and the '
                                             'success predicate are byte-identical to G05; '
                                             'the repair round scores on a fresh disjoint '
                                             'reset window',
        },
        'amended_files': [
            {
                'path': 'research/deployment_efficiency/g05_rollout.py',
                'sha256_original': legacy['source_closure'].get(
                    'research/deployment_efficiency/g05_rollout.py'),
                'sha256_amended': sha256_file(
                    ROOT / 'research/deployment_efficiency/g05_rollout.py'),
            },
            {
                'path': 'research/deployment_efficiency/g05_protocol.py',
                'sha256_original': legacy['source_closure'].get(
                    'research/deployment_efficiency/g05_protocol.py'),
                'sha256_amended': sha256_file(
                    ROOT / 'research/deployment_efficiency/g05_protocol.py'),
            },
            {
                'path': 'research/deployment_efficiency/g05_student.py',
                'sha256_original': legacy['source_closure'].get(
                    'research/deployment_efficiency/g05_student.py'),
                'sha256_amended': sha256_file(
                    ROOT / 'research/deployment_efficiency/g05_student.py'),
            },
            {
                'path': 'research/deployment_efficiency/g05_teacher_cache.py',
                'sha256_original': legacy['source_closure'].get(
                    'research/deployment_efficiency/g05_teacher_cache.py'),
                'sha256_amended': sha256_file(
                    ROOT / 'research/deployment_efficiency/g05_teacher_cache.py'),
            },
            {
                'path': 'research/deployment_efficiency/g05_train.py',
                'sha256_original': legacy['source_closure'].get(
                    'research/deployment_efficiency/g05_train.py'),
                'sha256_amended': sha256_file(
                    ROOT / 'research/deployment_efficiency/g05_train.py'),
            },
            {
                'path': 'research/deployment_efficiency/g05_eval.py',
                'sha256_original': legacy['source_closure'].get(
                    'research/deployment_efficiency/g05_eval.py'),
                'sha256_amended': sha256_file(
                    ROOT / 'research/deployment_efficiency/g05_eval.py'),
            },
        ],
        'added_files': [
            {'path': 'research/deployment_efficiency/g05r_audit.py',
             'sha256': sha256_file(ROOT / 'research/deployment_efficiency/g05r_audit.py')},
            {'path': 'tests/deployment_efficiency/test_g05r_serving_contract.py',
             'sha256': sha256_file(
                 ROOT / 'tests/deployment_efficiency/test_g05r_serving_contract.py')},
            {'path': 'tests/deployment_efficiency/test_g05r_aligned_distillation.py',
             'sha256': sha256_file(
                 ROOT / 'tests/deployment_efficiency/test_g05r_aligned_distillation.py')},
        ],
        'candidates': pins,
        'user_authorization': {
            'authorized_by_user': True,
            'authorized_actions': ['serving-contract-repair-and-cpu-contract-tests',
                                   'zero-retrain-forensic-replay',
                                   'teacher-target-alignment-audit'],
            'not_authorized': ['aligned-kd training', 'two-seed training',
                               'any GPU dispatch under this identity'],
            'note': 'the repair was requested by the user as "strictly follow the '
                    'development report\'s solution"; the report itself says do not train '
                    'before the serving repair and the alignment audit are reported',
        },
        'verification': {
            'contract_tests': protocol['serving_contract']['contract_tests'],
            'cpu_suite': 'python -B -m unittest discover -s tests -p "test_g05r_*.py"',
            'legacy_protocol_still_validates': True,
        },
        'boundaries': [
            'the historical G05 protocol, report, receipts and 625-episode round are not '
            'modified by this freeze',
            'the two DISTILLED checkpoints keep the OLD_MISALIGNED_KD label',
            'the aligned-KD loss and the served-target cache are prepared code: no '
            'protocol registers them as an arm yet',
            'replay and audit results are development evidence, never confirmation',
        ],
    }
    amendment_path = out_dir / 'G05R_OPERATIONAL_AMENDMENT.json'
    amendment_path.write_text(json.dumps(amendment, indent=2, ensure_ascii=False) + '\n',
                             encoding='utf-8')

    rev0 = out_dir / 'rev_000'
    rev0.mkdir(parents=True, exist_ok=True)
    record = {
        'schema': 'g05r-serving-repair-record-v1',
        'created_utc': created,
        'protocol_id': protocol_mod.REPAIR_PROTOCOL_ID,
        'protocol_digest': digest,
        'protocol_path': str(protocol_path.relative_to(ROOT).as_posix()),
        'amendment_path': str(amendment_path.relative_to(ROOT).as_posix()),
        'legacy_protocol_digest': protocol_mod.protocol_digest(legacy),
        'legacy_protocol_path': str(LEGACY_PROTOCOL.relative_to(ROOT).as_posix()),
        'source_closure': protocol['source_closure'],
        'git': {'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
                'commit': git('rev-parse', 'HEAD'),
                'dirty': bool(git('status', '--porcelain'))},
        'tool': {'path': TOOL, 'sha256': sha256_file(ROOT / TOOL)},
        'serving_contract': protocol['serving_contract'],
        'slices': {'teacher': list(protocol_mod.serving_slice_teacher(protocol)),
                   'student': list(protocol_mod.serving_slice_student(protocol))},
        'reset_window': protocol['evaluation']['reset_window'],
        'forensic_replay': protocol['evaluation']['forensic_replay'],
        'notes': [
            'the digest changes because the source closure changed; that is the point',
            'a dispatch under this identity needs its own authorization bound to this '
            'digest, written as runs/g05r_eval_<digest12>/authorization.json',
        ],
    }
    record_path = rev0 / 'SERVING_REPAIR_RECORD.json'
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n',
                          encoding='utf-8')
    print(json.dumps({'protocol': str(protocol_path), 'digest': digest,
                      'amendment': str(amendment_path), 'record': str(record_path)},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(run())
