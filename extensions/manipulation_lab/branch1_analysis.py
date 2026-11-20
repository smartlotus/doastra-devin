"""Independent B1 analysis; never imported by the frozen P2 runtime.

Result manifests and corrected root bootstrap are written only to explicitly chosen
report directories. This module changes neither P2 inference nor its registered gate.
"""
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np

BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 918099
METHOD = 'paired-reset-root-percentile-bootstrap-v2'


def digest(value):
    persisted = json.loads(json.dumps(value, allow_nan=False))
    return hashlib.sha256(json.dumps(persisted, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def paired_differences(candidate, reference, roots):
    if not roots or len(set(roots)) != len(roots):
        raise ValueError('Reset roots must be nonempty and unique')
    def index(rows):
        result = {}
        for row in rows:
            root = row['seed']
            if root in result or root not in roots:
                raise ValueError('Duplicate or unexpected reset root')
            if type(row['success']) is not bool:
                raise ValueError('Success must be an explicit finite boolean')
            result[root] = int(row['success'])
        if set(result) != set(roots):
            raise ValueError('Missing reset roots; incomplete evidence cannot be dropped')
        return result
    a, b = index(candidate), index(reference)
    return {root: a[root] - b[root] for root in roots}


def bootstrap_means(deltas, roots):
    if not roots or len(set(roots)) != len(roots) or set(deltas) != set(roots):
        raise ValueError('Missing, duplicate or unexpected reset roots')
    vector = np.asarray([deltas[r] for r in roots], dtype=float)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError('Root differences must be finite scalar values')
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(roots), size=(BOOTSTRAP_SAMPLES, len(roots)))
    return vector[indices].mean(axis=1) * 100


def bootstrap(deltas, roots):
    return [round(float(v), 2) for v in np.percentile(bootstrap_means(deltas, roots), [2.5, 97.5])]


def _content(output, plan, result):
    if result.get('protocol') != plan.get('protocol'):
        raise ValueError('Protocol mismatch')
    if digest(read(output / 'RESULTS.json')) != digest(result):
        raise ValueError('Committed result content changed')


def verify_results(output, plan, result, *, legacy_addendum=None):
    output = Path(output)
    manifest = read(output / 'RESULTS_MANIFEST.json')
    _content(output, plan, result)
    if manifest.get('protocol') != plan.get('protocol'):
        raise ValueError('Manifest protocol changed')
    if 'plan_sha256' not in manifest:
        if legacy_addendum is None:
            raise ValueError('LEGACY_MANIFEST_MISSING_PLAN_SHA256: independent addendum required')
        binding = read(legacy_addendum)
        if binding.get('schema') != 'cubeplace-b1-legacy-result-addendum-v1' or binding.get('legacy_manifest_sha256') != file_sha(output / 'RESULTS_MANIFEST.json'):
            raise ValueError('Legacy addendum identity changed')
    else:
        binding = manifest
        if manifest.get('schema') != 'cubeplace-b1-results-manifest-v2':
            raise ValueError('Unsupported result manifest schema')
    if binding.get('plan_sha256') != digest(plan) or binding.get('result_sha256') != digest(result):
        raise ValueError('Committed plan or result changed')
    if 'RESULTS.json' not in manifest.get('files', {}):
        raise ValueError('Manifest omits result artifact')
    for name, expected in manifest['files'].items():
        if Path(name).name != name or name == 'RESULTS_MANIFEST.json':
            raise ValueError('Invalid result artifact path')
        if file_sha(output / name) != expected:
            raise ValueError('Committed result artifact bytes changed')
    return manifest


def write_artifact_bundle(output, plan, result):
    """Byte integrity only. A caller cannot turn complete=True into scientific proof."""
    output = Path(output)
    if result.get('complete') is True:
        raise ValueError('Scientific completion requires recompute_p2 and write_scientific_results')
    if output.exists():
        return verify_results(output, plan, result)
    if result.get('protocol') != plan.get('protocol'):
        raise ValueError('Protocol mismatch')
    data = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n'
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / ('.pending-b1-results-' + uuid.uuid4().hex)
    staging.mkdir()
    (staging / 'RESULTS.json').write_text(data, encoding='utf-8')
    manifest = {'schema': 'cubeplace-b1-results-manifest-v2', 'protocol': plan['protocol'],
                'plan_sha256': digest(plan), 'result_sha256': digest(result),
                'verification_scope': 'artifact_bytes_only', 'scientific_validity_checked': False,
                'files': {'RESULTS.json': file_sha(staging / 'RESULTS.json')}}
    (staging / 'RESULTS_MANIFEST.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    os.rename(staging, output)
    return verify_results(output, plan, result)


def strict_arm_rows(plan, unit, *, reference=False):
    """Check uncoerced receipt labels before the native trace/contract verification."""
    from manipulation_lab.storage import inside
    from manipulation_lab.residual_results import _arm_rows, _reference_rows
    directory = inside(unit['run'])
    manifest = read(directory / 'manifest.json')
    roots = [r['seed'] for r in plan['initial_states']]
    labels = []
    for job in manifest['jobs']:
        receipt = read(directory / 'episodes' / f"{job['index']:03d}/episode.json")
        if type(receipt.get('success')) is not bool:
            raise ValueError('Raw success must be boolean; no truthiness coercion')
        if receipt.get('termination') not in ('success', 'timeout', 'policy_failure'):
            raise ValueError('Missing or technical outcome cannot enter a complete scientific result')
        if receipt['success'] != (receipt['termination'] == 'success'):
            raise ValueError('Success/termination disagree')
        labels.append({'seed': receipt['seed'], 'success': receipt['success']})
    paired_differences(labels, labels, roots)
    checked = _reference_rows(plan, unit) if reference else _arm_rows(plan, unit)
    paired_differences(checked, labels, roots)
    return checked


def recompute_p2(plan):
    """Scientific result comes only from exact native manifests, receipts and traces."""
    from manipulation_lab.storage import inside
    from manipulation_lab.residual_contract import committed_head, validate_plan
    validate_plan(plan)
    roots = [r['seed'] for r in plan['initial_states']]
    if len(roots) != 10:
        raise ValueError('P2 requires all ten registered roots')
    unit = next(u for u in plan['units'] if u['kind'] == 'evaluation')
    if not (inside(unit['run']) / 'manifest.json').is_file():
        raise ValueError('INCOMPLETE: original P2 candidate has no evaluation manifest')
    head = committed_head(plan)
    receipt = read(head / 'head.json')
    if file_sha(head / 'head.pt') != receipt['sha256']:
        raise ValueError('Head bytes changed')
    head_run = inside(next(u['run'] for u in plan['units'] if u['kind'] == 'residual_training'))
    training_manifest = read(head_run / 'manifest.json')
    training_report = read(head_run / 'TRAINING_REPORT.json')
    if (receipt['step'] != plan['training']['updates']
            or receipt['base_checkpoint_sha256'] != plan['models'][0]['checkpoint_sha256']
            or digest(training_manifest['identity']) != receipt['training_identity']
            or training_manifest['identity_hash'] != receipt['training_identity']
            or training_report['identity_hash'] != receipt['training_identity']):
        raise ValueError('Head endpoint/lineage differs from registered training')
    identity = read(inside(unit['run']) / 'manifest.json')['identity']
    marker = identity.get('terminal_residual', {})
    expected = {'sha256': receipt['sha256'], 'head_step': receipt['step'],
                'training_identity': receipt['training_identity'], 'contract': receipt['spec'],
                'feature_names': receipt['feature_names'], 'permitted_features': receipt['permitted_features']}
    if any(marker.get(k) != v for k, v in expected.items()):
        raise ValueError('Candidate did not execute the registered head contract')
    if identity.get('source') != 'student_act_with_learned_terminal_residual' or identity.get('placement_feedback') not in (None, {}):
        raise ValueError('Candidate must be an unassisted student with the registered head')
    candidate = strict_arm_rows(plan, unit)
    refs = {u['feedback']['mode']: strict_arm_rows(plan, u, reference=True) for u in plan['reference_units']}
    baseline = refs['baseline']
    differences = paired_differences(candidate, baseline, roots)
    regressions = [r for r, d in differences.items() if d < 0]
    point = sum(differences.values()) / 10 * 100
    counts = {f'{a}{b}': sum(int(c['success']) == a and int(x['success']) == b for c, x in zip(
        sorted(candidate, key=lambda r: r['seed']), sorted(baseline, key=lambda r: r['seed'])))
        for a in (0, 1) for b in (0, 1)}
    return {'schema': 'cubeplace-b1-scientific-p2-v2', 'protocol': plan['protocol'],
            'complete': True, 'roots': roots, 'episodes': candidate, 'reference_episodes': refs,
            'paired_differences': differences, 'discordant_and_concordant_counts_candidate_baseline': counts,
            'primary_difference_pp': point, 'bootstrap_interval_pp': bootstrap(differences, roots),
            'interval_limit': 'Ten reused development roots, one optimizer seed; degenerate bootstrap is not population certainty',
            'verdict': 'REGRESSION_BLOCKED' if regressions else 'DEVELOPMENT_SIGNAL' if point >= 10 else 'NO_SIGNAL',
            'states_regressed': regressions, 'head_sha256': receipt['sha256'],
            'science_validation': 'Exact original run contracts, trace bytes and outcomes verified; no caller complete flag'}


def write_scientific_results(output, plan, result):
    """Independently recompute before exporting all three closeout artifacts."""
    import csv
    import io
    actual = recompute_p2(plan)
    if digest(result) != digest(actual):
        raise ValueError('Caller result differs from verified original episode evidence')
    output = Path(output)
    if output.exists():
        return verify_results(output, plan, result)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / ('.pending-b1-scientific-' + uuid.uuid4().hex)
    staging.mkdir()
    (staging / 'RESULTS.json').write_text(json.dumps(actual, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['root', 'candidate_success', 'baseline_success', 'delta'])
    cand = {r['seed']: r['success'] for r in actual['episodes']}
    base = {r['seed']: r['success'] for r in actual['reference_episodes']['baseline']}
    for root in actual['roots']:
        writer.writerow([root, cand[root], base[root], actual['paired_differences'][root]])
    (staging / 'EPISODES.csv').write_text(stream.getvalue(), encoding='utf-8', newline='')
    (staging / 'REPORT.md').write_text(
        '# Independent Cube P2 closeout\n\n' + actual['verdict'] + '\n\n' +
        f"Candidate-baseline: {actual['primary_difference_pp']:+.2f}pp; interval {actual['bootstrap_interval_pp']}.\n\n" +
        actual['interval_limit'] + '\n', encoding='utf-8')
    manifest = {'schema': 'cubeplace-b1-results-manifest-v2', 'protocol': plan['protocol'],
                'plan_sha256': digest(plan), 'result_sha256': digest(actual),
                'verification_scope': 'original_episode_evidence_and_artifact_bytes', 'scientific_validity_checked': True,
                'files': {p.name: file_sha(p) for p in staging.iterdir()}}
    (staging / 'RESULTS_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    os.rename(staging, output)
    return verify_results(output, plan, result)


def command_events(actions, targets, carry):
    """Command-derived events only; no inference that an object was actually lifted."""
    actions, targets, carry = np.asarray(actions), np.asarray(targets), np.asarray(carry)
    if actions.ndim != 2 or actions.shape[1] != 4 or len(actions) == 0 or targets.shape != (len(actions), 3) or carry.shape != (len(actions),):
        raise ValueError('Command event arrays are misaligned')
    if not np.isfinite(actions).all() or not np.isfinite(targets).all():
        raise ValueError('Nonfinite command event input')
    closed, opened = actions[:, 3] > .5, actions[:, 3] <= 0
    result = []
    def append(name, mask, shift=0):
        indices = np.flatnonzero(mask)
        if len(indices):
            result.append((name, max(0, int(indices[0]) + shift)))
    append('initial_open', opened)
    append('close_command', closed & ~np.r_[False, closed[:-1]])
    append('closed_up_command_before', closed & (actions[:, 2] > .05), -1)
    append('commanded_lift_signal', carry)
    release = opened & carry
    append('release_command_after_carry', release)
    result.append(('minimum_command_height', int(np.argmin(targets[:, 2]))))
    prior_release = np.r_[False, np.maximum.accumulate(release)[:-1]]
    withdrawal = opened & (actions[:, 2] > .05) & prior_release
    append('withdrawal_command', withdrawal)
    return {'events': result, 'unknown_events': [] if withdrawal.any() else ['withdrawal_command'],
            'scope': 'Executed command history only; physical withdrawal requires separate Truth evidence'}


def write_legacy_addendum(output, plan, result, addendum):
    """External attestation of a caller-recomputed result; never repair old bytes."""
    output, addendum = Path(output).resolve(), Path(addendum).resolve()
    if addendum == output or output in addendum.parents:
        raise ValueError('Legacy addendum must be outside the historical result directory')
    manifest = read(output / 'RESULTS_MANIFEST.json')
    if 'plan_sha256' in manifest:
        raise ValueError('Not a legacy missing-plan manifest')
    _content(output, plan, result)
    if manifest.get('protocol') != plan.get('protocol'):
        raise ValueError('Protocol mismatch')
    for name, expected in manifest['files'].items():
        if Path(name).name != name or file_sha(output / name) != expected:
            raise ValueError('Legacy artifact bytes changed')
    payload = {'schema': 'cubeplace-b1-legacy-result-addendum-v1',
               'legacy_manifest_sha256': file_sha(output / 'RESULTS_MANIFEST.json'),
               'plan_sha256': digest(plan), 'result_sha256': digest(result),
               'basis': 'External caller recomputation; not evidence that the legacy writer bound this plan'}
    addendum.parent.mkdir(parents=True, exist_ok=True)
    with addendum.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, indent=2)
        stream.write('\n')
    return verify_results(output, plan, result, legacy_addendum=addendum)
