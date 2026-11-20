"""G05R2 pilot clearance: four measured evidence items, never a falling loss.

The pre-repair pilot was cleared because its loss went down. That only proves the
gradient path is alive. This tool implements the rule the repair registers: a
1000-update paired pilot earns its clearance only when all four of the following
exist and hold, and it writes the receipt the full-training entry refuses to run
without.

1. ``held_out_episode_prediction_metric`` - masked smooth-L1 of each arm over the
   bundle's validation episodes, isolated by episode identity. This is the held-out
   number the protocol promises; the per-checkpoint training diagnostic is a
   different quantity and may never stand in for it.
2. ``aligned_executable_six_metric`` - the student's executed six lanes against the
   cached served teacher target on the same windows. It answers "did the student
   actually learn the aligned teacher signal", not "is the loss small".
3. ``development_closed_loop_prefix`` - a small registered closed-loop prefix on the
   repaired serving contract. It needs a GPU, so it is read from a receipt and stays
   ``NOT_MEASURED`` until that run happens.
4. ``serving_contract_integration_test`` - the three counterexample contract tests,
   executed here and recorded with the test file hash.

Items 1, 2 and 4 are CPU-only. Item 3 is the only GPU dependency, which is why a
pilot can be inspected without a GPU and still cannot be cleared by accident.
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
PROTOCOL_PATH = RESULTS_DIR / 'G05R2_PROTOCOL.json'
BUNDLE_PATH = ROOT / 'runs/g05_data_bundle/bundle.json'
TEST_FILE = 'tests/deployment_efficiency/test_g05r_serving_contract.py'
DEFAULT_LIMIT = 128
CLEARANCE = 'PILOT_CLEARANCE.json'


def arm_run_dir(arm, seed, digest, root=ROOT):
    """The digest-keyed run directory one pilot arm trains into."""
    return Path(root) / f'runs/g05_{arm.lower()}_seed{seed}_{digest[:12]}'


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path, payload):
    import os
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                   encoding='utf-8')
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_protocol():
    from research.deployment_efficiency import g05_protocol as protocol_mod
    doc = protocol_mod.load_protocol(PROTOCOL_PATH)
    return doc, protocol_mod.protocol_digest(doc)


def _checkpoint_from(result_path, *, minimum_updates):
    """The arm's selected checkpoint, or the reason it cannot be used yet.

    A pilot run legitimately stops at ``updates < training.updates`` and is recorded
    as PARTIAL, so status alone must not be read as failure; the update count is
    what decides. A paused run is never treated as finished.
    """
    if not result_path.is_file():
        return None, f'no RESULT.json at {result_path.name}', None
    result = read_json(result_path)
    status = result.get('status')
    updates = int(result.get('updates') or 0)
    summary = {'status': status, 'updates': updates,
               'target_updates': result.get('target_updates'),
               'identity_hash': result.get('identity_hash')}
    if status == 'PAUSED':
        return None, 'the run is paused, not finished', summary
    if status not in ('COMPLETE', 'PARTIAL'):
        return None, f'unexpected run status {status!r}', summary
    if updates < int(minimum_updates):
        return None, (f'the run reached {updates} updates, below the pilot minimum '
                      f'{minimum_updates}'), summary
    checkpoint = (result.get('best') or {}).get('checkpoint')
    if not checkpoint:
        return None, 'RESULT.json carries no selected checkpoint', summary
    summary['loss_kind'] = (result.get('best') or {}).get('loss_kind')
    return checkpoint, None, summary


def held_out_metric(protocol, checkpoint, *, limit, device='cpu', seed_arm=None):
    """Masked smooth-L1 over the bundle's validation episodes (episode-isolated)."""
    import torch
    from research.deployment_efficiency import g05_data
    from research.deployment_efficiency import g05_student as student_mod
    from research.deployment_efficiency.g05_contract import NormalizationContract
    from research.deployment_efficiency.g05_student import masked_smooth_l1

    bundle = read_json(BUNDLE_PATH)
    contract = NormalizationContract.from_protocol(protocol)
    dataset = g05_data.WindowDataset(bundle, contract, bundle['validation_ids'])
    windows = list(dataset.windows)[:limit]
    model = student_mod.build_student(protocol['student'], contract, device=device)
    student_mod.load_checkpoint(checkpoint, model)
    model.eval()
    per_lane, total, count = [0.0] * int(protocol['information_contract']['horizon']), 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(windows), 8):
            batch = dataset.build_batch(windows[start:start + 8], device)
            prediction = model.forward(batch)
            loss, _lanes = masked_smooth_l1(prediction, batch['expert_actions'],
                                            batch['action_mask'])
            total += float(loss.detach())
            count += 1
            error = (prediction - batch['expert_actions']).abs().mean(dim=(0, 2))
            mask = batch['action_mask'].mean(dim=0)
            for lane in range(len(per_lane)):
                if float(mask[lane]) > 0:
                    per_lane[lane] += float(error[lane])
    if not count:
        raise SystemExit('no validation windows available')
    return {'windows': len(windows), 'episodes': len(bundle['validation_ids']),
            'masked_smooth_l1': total / count,
            'per_lane_mean_abs_error_m': [value / count for value in per_lane],
            'episode_isolated': True,
            'note': 'held-out by episode identity; this is the number the protocol '
                    'promises and the training diagnostic may not substitute for it'}


def aligned_six_metric(protocol, digest, checkpoint, *, limit, device='cpu',
                       served_root=None, bundle_path=None):
    """The student's executed lanes against the cached served teacher target."""
    import numpy as np
    import torch
    from research.deployment_efficiency import g05_data
    from research.deployment_efficiency import g05_student as student_mod
    from research.deployment_efficiency import g05_teacher_cache as cache_mod
    from research.deployment_efficiency.g05_contract import NormalizationContract

    root = Path(served_root) if served_root else cache_mod.served_cache_root(digest)
    served = cache_mod.read_served_cache(root, protocol)
    bundle = read_json(bundle_path or BUNDLE_PATH)
    contract = NormalizationContract.from_protocol(protocol)
    dataset = g05_data.WindowDataset(bundle, contract, bundle['train_ids'])
    executed = int(protocol['information_contract']['executed_chunk_length'])
    windows = list(zip(served['windows'], served['targets']))[:limit]
    model = student_mod.build_student(protocol['student'], contract, device=device)
    student_mod.load_checkpoint(checkpoint, model)
    model.eval()
    errors = []
    with torch.inference_mode():
        for start in range(0, len(windows), 8):
            block = windows[start:start + 8]
            batch = dataset.build_batch([row[0] for row in block], device)
            prediction = model.forward(batch)[:, :executed]
            target = torch.from_numpy(
                np.stack([np.asarray(row[1]) for row in block]).astype('float32')).to(device)
            mask = batch['action_mask'][:, :executed].unsqueeze(-1)
            errors.append(float(((prediction - target).abs() * mask).sum()
                                / max(1.0, float(mask.sum()) * prediction.shape[-1])))
    return {'windows': len(windows), 'executed_chunk_length': executed,
            'mean_abs_error_m': sum(errors) / max(1, len(errors)),
            'target': 'SERVED_TARGETS.npy (receipt-bound, aligned lanes)'}


def contract_test_item():
    """Run the three counterexample contract tests and record the outcome."""
    cmd = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', 'tests',
           '-p', 'test_g05r_serving_contract.py']
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    tail = (proc.stdout or '') + (proc.stderr or '')
    return {'status': 'PASS' if proc.returncode == 0 else 'FAIL',
            'exit_code': proc.returncode,
            'test_file': TEST_FILE,
            'test_file_sha256': sha256_file(ROOT / TEST_FILE),
            'command': ' '.join(cmd[1:]),
            'last_line': tail.strip().splitlines()[-1] if tail.strip() else None}


def _rel(path):
    """Project-relative when the path is inside the project, absolute otherwise."""
    path = Path(path)
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def closed_loop_prefix(out_dir):
    """Item 3 is GPU work: read its receipt, never invent it."""
    path = Path(out_dir) / 'CLOSED_LOOP_PREFIX.json'
    if not path.is_file():
        return {'status': 'NOT_MEASURED',
                'reason': 'the closed-loop development prefix needs a GPU run under its own '
                          'authorization; the receipt is absent',
                'expected_receipt': _rel(path)}
    payload = read_json(path)
    if payload.get('schema') != 'g05r2-closed-loop-prefix-v1':
        return {'status': 'INCOMPLETE', 'receipt': _rel(path),
                'reason': f"unexpected prefix receipt schema {payload.get('schema')!r}"}
    protocol, digest = load_protocol()
    if payload.get('protocol_digest') != digest:
        return {'status': 'INCOMPLETE', 'receipt': _rel(path),
                'reason': 'the prefix receipt belongs to a different protocol digest'}
    complete = payload.get('complete') is True
    return {'status': 'PASS' if complete else 'INCOMPLETE',
            'receipt': _rel(path),
            'payload': payload}


def check(out_dir, *, limit=DEFAULT_LIMIT, device='cpu', bc_run=None, kd_run=None):
    protocol, digest = load_protocol()
    if protocol['protocol_id'] != 'G05R2-ALIGNED-KD-V1':
        raise SystemExit(f"the clearance tool belongs to the aligned identity, got "
                         f"{protocol['protocol_id']!r}")
    seed = int(protocol['pilot']['seed'])
    minimum_updates = int(protocol['pilot']['updates'])
    overrides = {'BC_ONLY': bc_run, 'DISTILLED': kd_run}
    evidence = {}
    for arm in ('BC_ONLY', 'DISTILLED'):
        run_dir = Path(overrides[arm]) if overrides[arm] \
            else arm_run_dir(arm, seed, digest)
        checkpoint, reason, summary = _checkpoint_from(run_dir / 'RESULT.json',
                                                       minimum_updates=minimum_updates)
        if checkpoint is None:
            evidence[arm] = {'status': 'MISSING',
                             'run': str(run_dir.relative_to(ROOT).as_posix()),
                             'reason': reason, 'run_summary': summary}
            continue
        evidence[arm] = {
            'status': 'MEASURED',
            'run': str(run_dir.relative_to(ROOT).as_posix()),
            'run_summary': summary,
            'checkpoint': checkpoint,
            'held_out_episode_prediction_metric': held_out_metric(
                protocol, checkpoint, limit=limit, device=device),
            'aligned_executable_six_metric': aligned_six_metric(
                protocol, digest, checkpoint, limit=limit, device=device),
        }
    items = {
        'held_out_episode_prediction_metric': {
            'status': 'PASS' if all(
                (evidence.get(arm) or {}).get('status') == 'MEASURED'
                for arm in ('BC_ONLY', 'DISTILLED')) else 'INCOMPLETE',
            'per_arm': {arm: (evidence.get(arm) or {}).get(
                'held_out_episode_prediction_metric') for arm in ('BC_ONLY', 'DISTILLED')},
            'criterion': 'measured on both arms over episode-isolated validation material',
        },
        'aligned_executable_six_metric': {
            'status': 'PASS' if all(
                (evidence.get(arm) or {}).get('status') == 'MEASURED'
                for arm in ('BC_ONLY', 'DISTILLED')) else 'INCOMPLETE',
            'per_arm': {arm: (evidence.get(arm) or {}).get(
                'aligned_executable_six_metric') for arm in ('BC_ONLY', 'DISTILLED')},
            'criterion': 'measured on both arms against the receipt-bound served lanes',
        },
        'development_closed_loop_prefix': closed_loop_prefix(out_dir),
        'serving_contract_integration_test': contract_test_item(),
    }
    missing = [name for name, item in items.items() if item.get('status') not in ('PASS',)]
    ordered = list(protocol['pilot']['clearance_required_evidence'])
    verdict = 'PILOT_CLEARANCE_EARNED' if not missing else 'PILOT_CLEARANCE_INCOMPLETE'
    receipt = {
        'schema': 'g05r2-pilot-clearance-v1',
        'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'protocol_id': protocol['protocol_id'],
        'protocol_digest': digest,
        'run': str(Path(out_dir).relative_to(ROOT).as_posix()),
        'pilot_runs': {arm: str((Path(overrides[arm]) if overrides[arm]
                                 else arm_run_dir(arm, seed, digest)).relative_to(ROOT)
                                .as_posix()) for arm in ('BC_ONLY', 'DISTILLED')},
        'pilot': dict(protocol['pilot']),
        'clearance_rule': protocol['pilot']['clearance_rule'],
        'evidence': {name: items[name] for name in ordered},
        'missing': missing,
        'verdict': verdict,
        'interpretation_bounds': (
            'this receipt is a completeness gate: it shows the four evidence items exist '
            'and that the serving contract tests pass. It is NOT an efficacy result and it '
            'deliberately records no tuned threshold. Whether aligned distillation helps is '
            'decided by the closed-loop comparison against BC_ONLY on the same resets, and '
            'by nothing in this file.'),
        'tool': {'path': 'research/deployment_efficiency/g05r2_pilot.py',
                 'sha256': sha256_file(Path(__file__).resolve())},
    }
    # Self-hashed like every other run receipt: the gate that reads this file can tell
    # a measured clearance from an edited one.
    from research.deployment_efficiency import execution
    receipt['receipt_sha256'] = execution.sha256_text(execution.canonical(receipt))
    write_json(Path(out_dir) / CLEARANCE, receipt)
    return receipt


def require_authorization(out_dir, digest):
    """The clearance receipt unlocks a 16-GPU-hour phase: it needs a user decision."""
    from research.deployment_efficiency import execution
    auth_path = Path(out_dir) / 'authorization.json'
    if not auth_path.is_file():
        return (f'REFUSED: no authorization at {auth_path}\n'
                f'This measurement writes the receipt that unlocks G05R2-E, so it needs a '
                f'structured authorization bound to protocol digest {digest} with '
                f"authorized_actions containing 'pilot-clearance-check'.")
    auth = read_json(auth_path)
    execution.check_authorization(auth, action='pilot-clearance-check',
                                  protocol_digest=digest, run_root=out_dir)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default=None,
                        help='clearance output directory; defaults to '
                             'runs/g05r2_pilot_<digest12>')
    parser.add_argument('--bc-run', default=None, help='override the BC_ONLY run directory')
    parser.add_argument('--kd-run', default=None,
                        help='override the DISTILLED run directory')
    parser.add_argument('--limit', type=int, default=DEFAULT_LIMIT)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args(argv)
    _protocol, digest = load_protocol()
    out_dir = Path(args.run) if args.run else ROOT / f'runs/g05r2_pilot_{digest[:12]}'
    refusal = require_authorization(out_dir, digest)
    if refusal:
        print(refusal, file=sys.stderr)
        return 6
    receipt = check(out_dir, limit=args.limit, device=args.device,
                    bc_run=args.bc_run, kd_run=args.kd_run)
    print(json.dumps({'verdict': receipt['verdict'], 'missing': receipt['missing'],
                      'receipt': str(Path(out_dir) / CLEARANCE)},
                     indent=2, ensure_ascii=False))
    return 0 if receipt['verdict'] == 'PILOT_CLEARANCE_EARNED' else 4


if __name__ == '__main__':
    raise SystemExit(main())
