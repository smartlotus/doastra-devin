"""Independent pair receipt audit. Provider identity/release checked by caller."""
import hashlib
import json
import math
from pathlib import Path

from research.b1_exposure_screen_20261025.readback import read_archive
from research.b1_objective_pair_20261028.pair import paired_decision


def compare(actual, stored):
    if isinstance(actual, dict):
        return isinstance(stored, dict) and actual.keys() == stored.keys() and all(
            compare(v, stored[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return isinstance(stored, list) and len(actual) == len(stored) and all(
            compare(a, b) for a, b in zip(actual, stored))
    if isinstance(actual, float):
        return isinstance(stored, (float, int)) and math.isfinite(stored) and math.isclose(
            actual, stored, abs_tol=1e-12, rel_tol=0)
    return type(actual) is type(stored) and actual == stored


def audit_documents(docs, members, anchors, targets, contract):
    exit_record = docs['CHILD_EXIT.json']
    sup = docs['SUPERVISOR_INTENT.json']
    if (exit_record['returncode'] != 0 or exit_record['timed_out'] or exit_record['forced_kill']):
        raise ValueError('Child incomplete')
    if (sup['seconds'], sup['shutdown_grace'], sup['automatic_replay']) != (570, 30, False):
        raise ValueError('Pair supervisor budget differs')
    final = docs['result/TERMINAL.json']
    fields = ('status', 'updates', 'update_attempts', 'prediction_attempts', 'prediction_returns', 'restores', 'automatic_replay')
    if tuple(final[k] for k in fields) != ('COMPLETE_PAIRED_TRAINING_FIT_ONLY',
            {'uniform': 1000, 'dx4': 1000}, 2000, 1816, 1816, 2, False):
        raise ValueError('Incomplete or excess pair operations')
    if len(anchors) != 908 or final.get('active_arm') is not None or 'close_error_type' in final:
        raise ValueError('Invalid final closure')
    initial = None
    rows = {}
    expected_result_names = {'result/INTENT.json', 'result/TERMINAL.json'}
    for index, arm in enumerate(('uniform', 'dx4')):
        for name in ('RESTORE_START.json', 'INITIAL.json', 'FINAL.pt'):
            expected_result_names.add(f'result/{arm}_{name}')
        start = docs[f'result/{arm}_RESTORE_START.json']
        if start != {'arm': arm, 'attempt': index + 1}:
            raise ValueError('Restoration order differs')
        identity = docs[f'result/{arm}_INITIAL.json']
        current = {k: identity[k] for k in ('restored', 'runtime')}
        if initial is None:
            initial = current
        elif current != initial:
            raise ValueError('Unpaired model/optimizer/RNG/runtime')
        if identity['multiplier'] != (1 if arm == 'uniform' else 4):
            raise ValueError('Intervention differs')
        for step in range(1, 1001):
            prefix = f'result/{arm}_update_{step:04d}'
            expected_result_names.update((prefix + '_START.json', prefix + '_RETURN.json'))
            if docs[prefix + '_START.json'] != {'arm': arm, 'step': step}:
                raise ValueError('Update start differs')
            row = docs[prefix + '_RETURN.json']
            if row['arm'] != arm or row['step'] != step or not math.isfinite(row['loss']):
                raise ValueError('Update return differs')
        rows[arm] = []
        for i, anchor in enumerate(anchors):
            prefix = f'result/{arm}_anchor_{i:04d}'
            expected_result_names.update((prefix + '_START.json', prefix + '.json'))
            if docs[prefix + '_START.json'] != {'arm': arm, 'index': i}:
                raise ValueError('Prediction start differs')
            row = docs[prefix + '.json']
            if {k: v for k, v in row.items() if k not in ('prediction', 'target')} != anchor:
                raise ValueError('Anchor identity differs')
            if row['target'] != targets[(anchor['episode_id'], anchor['frame'])]:
                raise ValueError('Original independent target differs')
            if len(row['prediction']) != 4 or not all(math.isfinite(v) for v in row['prediction']):
                raise ValueError('Invalid prediction')
            rows[arm].append(row)
    if {name for name in members if name.startswith('result/')} != expected_result_names:
        raise ValueError('Missing or extra scientific receipt/checkpoint')
    result = paired_decision(rows, anchors, contract)
    if not compare(result, final['result']):
        raise ValueError('Stored result differs from recomputation')
    return {'status': 'PAIR_RECEIPTS_RECOMPUTED_NOT_PROVIDER_ACCEPTANCE', 'result': result,
            'provider_identity_verified': False, 'release_verified': False,
            'native_success_measured': False, 'independent_generalization': False}


def audit(root, schedule_path, targets, contract):
    raw = Path(schedule_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != contract['schedule']['sha256']:
        raise ValueError('Schedule identity differs')
    root = Path(root)
    receipt = json.loads((root / 'ARCHIVE.json').read_bytes())
    members, docs = read_archive(root / 'RESULTS.tar', receipt)
    return audit_documents(docs, members, json.loads(raw)['anchors'], targets, contract)
