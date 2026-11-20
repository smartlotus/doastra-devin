"""Local result transport/audit only; never allocate, load a model or replay queries."""
import argparse
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np
from research.b1_cloud_eval_20261021.adapter import read, sha
from research.pusht_formal_act_20261024.portable_unit.manifest import atomic
from .compare import compare
from .offline import inputs
from .worker import SCOPE_SHA

FILES = {'OPENED.json', 'EXECUTION_ENVIRONMENT.json', 'RESULT.json'} | {
    f'FRAME_{i:02d}_{kind}.json' for i in range(16) for kind in ('STARTED', 'RESULT')}
MEMBERS = {'INTENT.json'} | {'output/' + name for name in FILES}
MAX_FILE = 128 * 1024
MAX_ARCHIVE = 4 * 1024 * 1024


def audit_directory(root, candidate, intent_path):
    root, candidate, intent_path = Path(root), Path(candidate), Path(intent_path)
    if sha(root / 'SCOPE.json') != SCOPE_SHA:
        raise ValueError('Original comparison scope required')
    scope = read(root / 'SCOPE.json')
    intent = read(intent_path)
    expected_intent = dict(scope_sha256=SCOPE_SHA, model_id=scope['allowed_model'],
                           queries=16, native_calls=0, optimizer_updates=0, automatic_replay=False)
    if intent != expected_intent:
        raise ValueError('Original one-attempt intent required')
    contract, arrays = inputs(root / 'teacher', root / 'teacher/OFFLINE_TEACHER_PREFIX_CONTRACT.json')
    names = set()
    if candidate.exists():
        if candidate.is_symlink() or not candidate.is_dir():
            raise ValueError('Regular candidate directory required')
        for p in candidate.iterdir():
            if p.name not in FILES or p.is_symlink() or not p.is_file() or p.stat().st_size > MAX_FILE:
                raise ValueError('Unexpected or unsafe result file')
            names.add(p.name)
    binding = dict(root=944001, frames=list(range(16)), model_id=scope['allowed_model'],
                   model_sha256=scope['model']['model_sha256'],
                   stats_sha256=scope['model']['shared_stats_sha256'],
                   contract_sha256=scope['teacher_contract_sha256'])
    if names and ('OPENED.json' not in names or read(candidate / 'OPENED.json') != binding):
        raise ValueError('Original opened-model binding required')
    started, completed = [], []
    for i in range(16):
        start, result = f'FRAME_{i:02d}_STARTED.json', f'FRAME_{i:02d}_RESULT.json'
        if start in names:
            if read(candidate / start) != dict(frame=i, model_sha256=binding['model_sha256']):
                raise ValueError('Frame start model identity differs')
            started.append(i)
        if result in names:
            if start not in names:
                raise ValueError('Result has no original query start')
            row = read(candidate / result)
            raw = np.asarray(row['raw_action'], dtype=float)
            if (row['frame'] != i or row['generated_H16_chunks'] != 1 or raw.shape != (4,)
                    or not np.isfinite(raw).all()
                    or not np.array_equal(row['teacher'], arrays['action'][i])
                    or not np.array_equal(np.asarray(row['memory_before'], dtype=np.float32),
                                          np.asarray(contract['rows'][i]['memory_channel_before_action'], dtype=np.float32))):
                raise ValueError('Original teacher, memory or finite query result differs')
            completed.append(i)
    if started != list(range(len(started))) or completed != list(range(len(completed))):
        raise ValueError('Sequential query prefix required')
    if len(started) - len(completed) not in (0, 1):
        raise ValueError('At most one unresolved query can be recorded')
    report = dict(status='INCOMPLETE_UNKNOWN_NO_REPLAY', scope_sha256=SCOPE_SHA,
                  recorded_started_frames=started, recorded_result_frames=completed,
                  unresolved_started_frames=sorted(set(started) - set(completed)),
                  automatic_replay=False, release_eligible=False,
                  provider_persistence_verified=False, runtime_execution_verified=False,
                  limits=['Local file integrity is not proof of CUDA execution or remote process closure.',
                          'Training-prefix fit is not closed-loop success or generalization.'])
    if 'RESULT.json' in names:
        if names != FILES:
            raise ValueError('Complete result requires all original query and environment records')
        report.update(status='LOCAL_COMPLETE_RESULT_VERIFIED_NOT_RUNTIME_ACCEPTANCE',
                      comparison=compare(root, candidate))
    report['file_sha256'] = {name: sha(candidate / name) for name in sorted(names)}
    report['intent_sha256'] = sha(intent_path)
    return report


def _archive_bytes(archive, expected_sha256, expected_bytes):
    archive = Path(archive)
    if (type(expected_bytes) is not int or not 0 < expected_bytes <= MAX_ARCHIVE
            or archive.stat().st_size != expected_bytes or sha(archive) != expected_sha256):
        raise ValueError('Expected external archive bytes/SHA differ or exceed limit')
    result = {}
    # Fixed allowlist also rejects traversal, absolute paths, directories and aliases.
    with tarfile.open(archive, 'r:*') as tf:
        for member in tf:
            if (member.name not in MEMBERS or member.name in result or not member.isfile()
                    or not 0 <= member.size <= MAX_FILE):
                raise ValueError('Unexpected, duplicate, linked or oversized archive member')
            result[member.name] = tf.extractfile(member).read()
    if 'INTENT.json' not in result:
        raise ValueError('Archive must retain original attempt intent')
    return result


def receive_archive(root, archive, expected_sha256, expected_bytes, destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError('No overwrite or duplicate result receipt')
    data = _archive_bytes(archive, expected_sha256, expected_bytes)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.b1_receive_', dir=destination.parent) as temp:
        staged = Path(temp) / 'received'
        staged.mkdir()
        for name, raw in data.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        audit = audit_directory(root, staged / 'output', staged / 'INTENT.json')
        audit['archive'] = dict(bytes=expected_bytes, sha256=expected_sha256)
        atomic(staged / 'LOCAL_AUDIT.json', audit)
        # Exclusive reservation prevents replacing an already existing destination.
        destination.mkdir(exist_ok=False)
        for path in sorted(staged.iterdir(), key=lambda p: p.name == 'LOCAL_AUDIT.json'):
            path.rename(destination / path.name)
    return audit


def seal_archive(root, candidate, intent_path, archive):
    """Keep the current worker untouched; package only its original evidence bytes."""
    audit = audit_directory(root, candidate, intent_path)
    archive = Path(archive)
    with tarfile.open(archive, 'x') as tf:
        tf.add(intent_path, arcname='INTENT.json', recursive=False)
        for name in sorted(audit['file_sha256']):
            path = Path(candidate) / name
            if sha(path) != audit['file_sha256'][name]:
                raise ValueError('Result changed while packaging')
            tf.add(path, arcname='output/' + name, recursive=False)
    ref = dict(bytes=archive.stat().st_size, sha256=sha(archive))
    # Compare the actual sealed member bytes to the audit, including the intent.
    import hashlib
    data = _archive_bytes(archive, ref['sha256'], ref['bytes'])
    expected = {'INTENT.json': audit['intent_sha256']} | {
        'output/' + name: value for name, value in audit['file_sha256'].items()}
    if {name: hashlib.sha256(raw).hexdigest() for name, raw in data.items()} != expected:
        raise ValueError('Sealed archive changed from audited evidence')
    return dict(archive=ref, audit=audit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('audit', 'seal', 'receive'):
        sub = actions.add_parser(action)
        sub.add_argument('--inputs', required=True)
        if action in ('audit', 'seal'):
            sub.add_argument('--candidate', required=True)
            sub.add_argument('--intent', required=True)
        if action in ('seal', 'receive'):
            sub.add_argument('--archive', required=True)
        if action == 'receive':
            sub.add_argument('--sha256', required=True)
            sub.add_argument('--bytes', required=True, type=int)
            sub.add_argument('--destination', required=True)
    args = parser.parse_args(argv)
    if args.action == 'audit':
        result = audit_directory(args.inputs, args.candidate, args.intent)
    elif args.action == 'seal':
        result = seal_archive(args.inputs, args.candidate, args.intent, args.archive)
    else:
        result = receive_archive(args.inputs, args.archive, args.sha256, args.bytes, args.destination)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
