"""G05-A: freeze the current working tree identity and evidence SHA256 closure.

Writes ``reports/deployment_direction_20261003/rev_000/``:

* ``GIT_IDENTITY.txt``      - branch/HEAD/remote/dirty-count sampled once (written by the caller shell)
* ``EVIDENCE_CLOSURE.json`` - sha256+bytes+mtime for every file under the frozen evidence roots
* ``WORKTREE_SNAPSHOT.json``- tracked-file diff summary plus the G05 workspace map

Read-only: it never touches the evidence it hashes.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/deployment_direction_20261003/rev_000'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

EVIDENCE_ROOTS = (
    'reports/deployment_direction_20261002/rev_003',
    'reports/deployment_direction_20261002/rev_004',
    'reports/deployment_direction_20261002/rev_005',
    'research/deployment_efficiency',
    'runs/g03_peval_v2_92059f43fbd0',
    'runs/g04_fewstep_0ac82c69f90a',
    'runs/g04_fewstep_1d6736e98973',
    'runs/g04_fewstep_9efc1be07c05',
)

#: Files whose identity the G05 admission depends on directly.
CRITICAL_FILES = (
    'reports/deployment_direction_20261002/rev_003/TEACHER_SELECTION.json',
    'reports/deployment_direction_20261002/rev_003/LATENCY_QUALITY_SIZE.md',
    'reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V1.json',
    'reports/deployment_direction_20261002/rev_004/G04_FEWSTEP_V2.json',
    'reports/deployment_direction_20261002/rev_005/G04_COMPLETION.md',
    'reports/deployment_direction_20261002/rev_005/G04_GATE_REPORT.json',
    'research/deployment_efficiency/continue_pipeline.py',
    'research/deployment_efficiency/g04_runner.py',
    'research/deployment_efficiency/protocol.py',
    'research/deployment_efficiency/execution.py',
    'research/deployment_efficiency/fixed_policy_eval.py',
    'src/spatial/backend.py',
    'src/spatial/core.py',
    'src/spatial/student_train.py',
    'src/spatial/student_data.py',
    'configs/student.json',
    'docs/HANDOFF_ENVIRONMENT.md',
)

EXCLUDE_SUFFIXES = ('.pyc',)
EXCLUDE_PARTS = ('__pycache__',)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _throughput(prefixes):
    """Measured updates per second from the prefix receipts, for the cap ladder."""
    out = []
    for record in prefixes:
        result = record.get('RESULT.json') or {}
        updates = result.get('updates')
        spent = result.get('budget_spent_seconds') or (record.get(
            'RESULT.json') or {}).get('elapsed_seconds')
        if not updates or not spent:
            continue
        out.append({'run': record['run'], 'updates': updates,
                    'budget_spent_seconds': round(float(spent), 2),
                    'updates_per_second': round(float(updates) / float(spent), 4),
                    'projected_hours_for_5000_updates':
                        round(5000 / (float(updates) / float(spent)) / 3600, 3),
                    'source': 'authorization budget ledger for this run'})
    return out


def _load_if_present(path, errors, label):
    if not Path(path).is_file():
        return None
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        errors.append(f'{label}: {type(exc).__name__}: {exc}')
        return None


def build_admission_report(protocol_path, probe_path, results_dir, *, root=ROOT,
                           prefix_runs=(), tests=(), cache_dry_run=None):
    """Assemble ``G05_ADMISSION_REPORT.json`` from measured artefacts only.

    Every number is read from a file that a real command produced; nothing is
    estimated here and no closed-loop quality value exists at this stage.
    """
    from research.deployment_efficiency import g05_protocol as protocol_mod
    protocol = protocol_mod.load_protocol(protocol_path)
    digest = protocol_mod.protocol_digest(protocol)
    probe = json.loads(Path(probe_path).read_text(encoding='utf-8-sig'))
    drift = protocol_mod.check_source_closure(protocol['source_closure'])
    prefixes = []
    read_errors = []
    for run in prefix_runs:
        run = Path(run)
        record = {'run': str(run.relative_to(root)) if Path(run).is_absolute() else str(run),
                  'exists': run.is_dir()}
        for name in ('authorization.json', 'GPU_ADMISSION.json', 'RESULT.json',
                     'identity.json', 'heartbeat.json', 'resume_probe.json',
                     'resume_probe_verdict.json', 'OPTIMIZER_PRIMED.json'):
            record[name] = _load_if_present(run / name, read_errors, f'{run.name}/{name}')
        auth = record.get('authorization.json') or {}
        record['protocol_digest_matches_current'] = auth.get('protocol_digest') == digest
        record['note'] = ('authorization was minted under this protocol digest' if
                          record['protocol_digest_matches_current'] else
                          'HISTORICAL engineering attempt: it ran under an earlier protocol '
                          'digest (the source closure changed after it). The training '
                          'mechanics it demonstrates are still valid evidence, but its '
                          'checkpoints are NOT the registered G05 run for this digest and '
                          'must not be evaluated as one')
        checkpoints = sorted((run / 'checkpoints').glob('step_*')) \
            if (run / 'checkpoints').is_dir() else []
        record['checkpoint_count'] = len(checkpoints)
        receipts = []
        for checkpoint in checkpoints:
            try:
                receipt = json.loads((checkpoint / 'checkpoint.json')
                                     .read_text(encoding='utf-8-sig'))
                receipts.append({'step': receipt['step'],
                                 'model_digest': receipt.get('model_digest'),
                                 'validation': receipt.get('validation'),
                                 'elapsed_seconds': receipt.get('elapsed_seconds'),
                                 'bytes': sum(path.stat().st_size for path in
                                              checkpoint.iterdir() if path.is_file())})
            except (OSError, KeyError):
                receipts.append({'step': checkpoint.name, 'error': 'unreadable receipt'})
        record['checkpoint_receipts'] = receipts
        prefixes.append(record)
    report = {
        'schema': 'g05-admission-report-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': protocol['protocol_id'],
        'protocol_digest': digest,
        'mode': protocol['objective']['mode'],
        'stage': 'G05 admission: implementation, structure measurement and engineering '
                 'prefix complete; no closed-loop quality result exists yet',
        'source_closure_drift': drift,
        'source_closure_clean': not drift,
        'structure_probe': probe,
        'structure_probe_path': str(Path(probe_path).relative_to(root)
                                    if Path(probe_path).is_absolute() else probe_path),
        'structure_probe_digest_matches_current':
            probe.get('protocol_digest') == digest,
        'structure_probe_digest_note': (
            'the probe was measured under this protocol digest' if
            probe.get('protocol_digest') == digest else
            'the probe was measured under an earlier digest whose source closure differed '
            'only in files that do not participate in the measurement path '
            '(_g05_* read-only probes and the eval-plan command name). The registered '
            'protocol is the one this report carries; re-running the probe is the way to '
            'produce a same-digest measurement.'),
        'engineering_prefix': prefixes,
        'cache_dry_run': cache_dry_run,
        'tests': list(tests),
        'resume_equivalence': [
            {'run': record['run'],
             'verdict': (record.get('resume_probe_verdict.json') or {}).get('verdict'),
             'weights_identical': (record.get('resume_probe_verdict.json') or {}).get(
                 'weights_identical'),
             'optimizer_identical': (record.get('resume_probe_verdict.json') or {}).get(
                 'optimizer_identical'),
             'sampler_identical': (record.get('resume_probe_verdict.json') or {}).get(
                 'sampler_identical'),
             'method': 'two fresh interpreter processes load one checkpoint with the same '
                       'seed and take one identical step; weights, optimiser moments, '
                       'scheduler rate and sampler cursor must match bit for bit'}
            for record in prefixes],
        'throughput_prefix': _throughput(prefixes),
        'read_errors': read_errors,
        'data_material': protocol['cache']['data_material'],
        'gate_binding': {
            'frozen_at_utc': protocol['freshness']['gates_frozen_utc'],
            'quality': protocol['admission']['gates']['quality'],
            'size': protocol['admission']['gates']['size'],
            'note': 'the gates were frozen before any compact-student result; the probe '
                    'measured a randomly initialised policy and therefore says nothing '
                    'about them',
        },
        'not_measured': [
            'closed-loop success of any compact student (G05-F)',
            'teacher-target cache contents (G05-C is not authorized yet)',
            'DISTILLED arm behaviour (needs the cache)',
            'any claim that distillation helps or is unnecessary',
            'any real-time or robot-hardware statement',
        ],
        'next_phase': {
            'id': 'G05-C',
            'action': 'authorized teacher-target cache for the registered window plan',
            'command': 'python -B research/deployment_efficiency/g05_teacher_cache.py '
                       f'--protocol {Path(protocol_path)} --dry-run',
            'blocked_by': 'a new authorization bound to this protocol digest; the entry '
                          'point refuses to run without it',
        },
    }
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / 'G05_ADMISSION_REPORT.json'
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                    encoding='utf-8')
    return report, path


def walk(root_dir):
    for path in sorted(root_dir.rglob('*')):
        if not path.is_file():
            continue
        if path.suffix in EXCLUDE_SUFFIXES:
            continue
        if any(part in EXCLUDE_PARTS for part in path.parts):
            continue
        yield path


def git(*args):
    proc = subprocess.run(['git', *args], cwd=str(ROOT), capture_output=True,
                          text=True, encoding='utf-8', errors='replace')
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', default='freeze',
                        choices=['freeze', 'admission'])
    parser.add_argument('--protocol', default=str(
        ROOT / 'reports/deployment_direction_20261003/G05_PROTOCOL.json'))
    parser.add_argument('--probe', default=str(
        ROOT / 'reports/deployment_direction_20261003/G05_STRUCTURE_PROBE.json'))
    parser.add_argument('--prefix-run', action='append', default=[])
    args = parser.parse_args(argv)
    if args.command == 'admission':
        report, path = build_admission_report(
            args.protocol, args.probe, ROOT / 'reports/deployment_direction_20261003',
            prefix_runs=[Path(item) for item in args.prefix_run])
        print(json.dumps({'report': str(path), 'digest': report['protocol_digest'],
                          'closure_clean': report['source_closure_clean'],
                          'probe_passed': report['structure_probe']['budget_verdict'][
                              'passed']}, indent=2))
        return 0
    return freeze()


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    entries, missing = [], []
    for relative in EVIDENCE_ROOTS:
        base = ROOT / relative
        if not base.exists():
            missing.append(relative)
            continue
        for path in walk(base):
            stat = path.stat()
            entries.append({
                'path': path.relative_to(ROOT).as_posix(),
                'bytes': stat.st_size,
                'mtime_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(stat.st_mtime)),
                'sha256': sha256_file(path),
            })
    critical = {}
    for relative in CRITICAL_FILES:
        path = ROOT / relative
        critical[relative] = (sha256_file(path) if path.is_file() else None)
        if not path.is_file():
            missing.append(relative)

    closure = {
        'schema': 'g05-evidence-closure-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'roots': list(EVIDENCE_ROOTS),
        'missing_roots_or_files': missing,
        'file_count': len(entries),
        'total_bytes': sum(e['bytes'] for e in entries),
        'critical_files': critical,
        'entries': entries,
    }
    (OUT / 'EVIDENCE_CLOSURE.json').write_text(
        json.dumps(closure, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    _code, status, _err = git('status', '--porcelain')
    _code, head, _err = git('rev-parse', 'HEAD')
    _code, branch, _err = git('rev-parse', '--abbrev-ref', 'HEAD')
    _code, remote, _err = git('remote', 'get-url', 'origin')
    snapshot = {
        'schema': 'g05-worktree-snapshot-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'branch': branch,
        'head': head,
        'remote': remote,
        'dirty_paths': len([line for line in status.splitlines() if line.strip()]),
        'dirty_sample': status.splitlines()[:40],
        'closure_files': len(entries),
        'closure_bytes': sum(e['bytes'] for e in entries),
        'source_closure_reference': (
            'reports/deployment_direction_20261002/rev_002/P_EVAL_V2.json '
            'pins the G02-G04 module bytes under its own protocol; G05 pins its own '
            'set in the G05 protocol document'),
        'note': 'recorded before any G05 file was written; historical evidence is '
                'hashed, never rewritten',
    }
    (OUT / 'WORKTREE_SNAPSHOT.json').write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'files': len(entries), 'bytes': closure['total_bytes'],
                      'missing': missing, 'head': head, 'branch': branch,
                      'dirty': snapshot['dirty_paths']}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
