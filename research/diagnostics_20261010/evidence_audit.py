"""Read-only CubePlace action evidence audit. Does not replay or train.

Authority for numeric constants: manipulation_lab.env.CubeEnv.step and TaskSpec.
This module intentionally does NOT infer a rejected action from a trace that
only contains successfully executed actions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

TARGET_INITIAL = np.array([0.22, -0.04, 0.09], dtype=np.float64)
BOX_LOW = np.array([0.13, -0.12, 0.012], dtype=np.float64)
BOX_HIGH = np.array([0.32, 0.13, 0.21], dtype=np.float64)
SCHEMA = 'doastra-cubeplace-action-observability-v1'


class EvidenceError(ValueError):
    pass


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding='utf-8-sig'))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _fault_class(error: str | None) -> str:
    if not error:
        return 'none_recorded'
    if 'Action leaves the development workspace' in error:
        return 'workspace_target_violation'
    if 'Unreachable action target: IK residual' in error:
        return 'ik_residual_rejection'
    if 'nonfinite_policy_action' in error:
        return 'nonfinite_raw_model_action'
    return 'other_recorded_failure'


def _observed_stage(blob, spec: dict, n: int) -> dict:
    """Historical contact/lift/near evidence; never use it to invent a cause."""
    needed = ('fixed_contact', 'moving_contact', 'table_contact', 'object_pose', 'goal_pose')
    if not set(needed).issubset(blob.files):
        return {'status': 'missing_required_truth_fields', 'missing': sorted(set(needed) - set(blob.files))}
    contact_a = np.asarray(blob['fixed_contact'], dtype=bool)
    contact_b = np.asarray(blob['moving_contact'], dtype=bool)
    table = np.asarray(blob['table_contact'], dtype=bool)
    obj = np.asarray(blob['object_pose'], dtype=np.float64)
    goal = np.asarray(blob['goal_pose'], dtype=np.float64)
    if any(len(a) != n + 1 for a in (contact_a, contact_b, table, obj, goal)):
        raise EvidenceError('truth/action temporal alignment mismatch')
    if obj.ndim != 2 or obj.shape[1] < 3 or goal.ndim != 2 or goal.shape[1] < 2:
        raise EvidenceError('object/goal position shape mismatch')
    if not np.isfinite(obj[:, :3]).all() or not np.isfinite(goal[:, :2]).all():
        raise EvidenceError('nonfinite observed truth')
    grasp = contact_a & contact_b
    lifted_now = grasp & (obj[:, 2] >= float(spec['cube_half_size']) + float(spec['lift_height'])) & ~table
    ever_lift = np.logical_or.accumulate(lifted_now)
    dxy_mm = np.linalg.norm(obj[:, :2] - goal[:, :2], axis=1) * 1000.0
    near = ever_lift & (dxy_mm <= 1000.0 * float(spec['place_tolerance']))
    return {
        'status': 'observed_only',
        'ever_double_contact_sampled': bool(grasp.any()),
        'ever_valid_lift_sampled': bool(ever_lift.any()),
        'ever_near_target_after_lift_sampled': bool(near.any()),
        'final_dxy_mm': round(float(dxy_mm[-1]), 3),
        'best_post_lift_dxy_mm': round(float(dxy_mm[ever_lift].min()), 3) if ever_lift.any() else None,
    }


def audit_episode(receipt_path: Path) -> dict:
    """Verify receipt+trace, summarize accepted actions, expose missing evidence."""
    receipt_path = Path(receipt_path).resolve(strict=True)
    receipt = _read_json(receipt_path)
    trace_path = receipt_path.parent / 'trace.npz'
    manifest_path = receipt_path.parent.parent.parent / 'manifest.json'
    if not trace_path.is_file() or not manifest_path.is_file():
        raise EvidenceError(f'missing trace or manifest for {receipt_path}')
    actual_hash = _sha256(trace_path)
    if actual_hash != receipt.get('trace_sha256'):
        raise EvidenceError(f'trace SHA256 mismatch for {trace_path}')
    manifest = _read_json(manifest_path)
    if receipt.get('identity') != manifest.get('identity_hash'):
        raise EvidenceError(f'episode/manifest identity mismatch: {receipt_path}')
    spec = manifest['identity']['spec']
    max_delta = float(spec['max_delta'])
    if not np.isfinite(max_delta) or max_delta <= 0:
        raise EvidenceError('invalid max_delta')
    n = int(receipt['steps'])
    if n < 0:
        raise EvidenceError('negative accepted steps')
    with np.load(trace_path, allow_pickle=False) as blob:
        if 'action' not in blob.files:
            raise EvidenceError('missing executed action')
        action = np.asarray(blob['action'], dtype=np.float64)
        if action.shape != (n, 4) or not np.isfinite(action).all():
            raise EvidenceError('executed action shape/finiteness mismatch')
        if (np.abs(action) > 1 + 1e-8).any():
            raise EvidenceError('executed action outside normalized range')
        targets = np.vstack((TARGET_INITIAL, TARGET_INITIAL + np.cumsum(action[:, :3] * max_delta, axis=0)))
        margin = np.minimum(targets - BOX_LOW, BOX_HIGH - targets).min(axis=1)
        if np.any(margin < -1e-7):
            raise EvidenceError('accepted target path contradicts CubeEnv workspace bounds')
        stage = _observed_stage(blob, spec, n)
        # As of 2026-10-10, raw predictions and the final rejected action are
        # not part of the frozen trace schema; proposed_action is post-clip.
        keys = set(blob.files)
        raw_available = 'raw_policy_action' in keys
        rejected_available = 'rejected_action' in keys
        proposed_available = 'proposed_action' in keys
        last_action = action[-1, :].tolist() if n else None
    termination = str(receipt.get('termination', 'unknown'))
    failure = _fault_class(receipt.get('error'))
    clipped = int(receipt.get('clipped_actions', 0))
    if clipped < 0:
        raise EvidenceError('negative clipped_actions')
    return {
        'evaluation_run': str(manifest_path.parent),
        'receipt': str(receipt_path),
        'seed': receipt.get('seed'),
        'episode_index': receipt.get('index'),
        'identity_hash': manifest['identity_hash'],
        'trace_sha256_verified': True,
        'accepted_actions': n,
        'termination': termination,
        'recorded_error': receipt.get('error'),
        'recorded_failure_class': failure,
        'raw_clipping_attempt_count_receipt': clipped,
        'raw_clip_step_indices_identifiable': False,
        'raw_action_field_present': raw_available,
        'post_clip_pre_feedback_field_present': proposed_available,
        'rejected_action_field_present': rejected_available,
        'rejected_action_value_identifiable': rejected_available,
        'last_accepted_executed_action': last_action,
        'last_accepted_target_xyz_m': [round(float(x), 8) for x in targets[-1]],
        'last_accepted_target_box_margin_mm': round(float(margin[-1] * 1000.0), 4),
        'minimum_accepted_target_box_margin_mm': round(float(margin.min() * 1000.0), 4),
        'accepted_targets_near_box_5mm': int(np.sum(margin[1:] <= 0.005)),
        'observed_behavior': stage,
        'critical_limit': ('The rejected candidate target and exact raw clipping time are absent from the '
                           'historical committed trace. Neither can be inferred from accepted-action path or '
                           'the aggregate clipped_actions receipt counter.'),
    }


def audit_project(project_root: Path, receipt_glob: str, *, max_receipts: int = 10000) -> dict:
    root = Path(project_root).resolve(strict=True)
    pattern = receipt_glob.replace('\\', '/')
    if pattern.startswith('/') or '..' in Path(pattern).parts or not pattern.endswith('episode.json'):
        raise EvidenceError('use a project-relative receipt glob ending in episode.json')
    found = sorted(root.glob(pattern))
    if not found:
        raise EvidenceError('no matching episode receipts; check run name and glob')
    if len(found) > max_receipts:
        raise EvidenceError(f'{len(found)} matches exceeds max_receipts={max_receipts}')
    episodes = []
    for item in found:
        if not item.resolve().is_relative_to(root):
            raise EvidenceError('receipt path escapes project root')
        episodes.append(audit_episode(item))
    return {
        'schema': SCHEMA,
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'project_root': str(root),
        'receipt_glob': pattern,
        'episodes_verified': len(episodes),
        'termination_counts': dict(sorted(Counter(e['termination'] for e in episodes).items())),
        'recorded_fault_counts': dict(sorted(Counter(e['recorded_failure_class'] for e in episodes).items())),
        'raw_clip_step_timings_resolved': 0,
        'new_episodes_executed': 0,
        'new_teacher_queries': 0,
        'new_training_updates': 0,
        'claim_scope': 'offline forensic visibility audit; not a cause or independent confirmation',
        'episodes': episodes,
    }


def _export(report: dict, project_root: Path, output: str | None) -> None:
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if output is None:
        print(serialized)
        return
    root = project_root.resolve()
    dest = (root / output).resolve()
    reports = (root / 'reports').resolve()
    if not dest.is_relative_to(reports) or dest.suffix.lower() != '.json':
        raise EvidenceError('outputs must be new JSON files under project_root/reports/')
    if dest.exists():
        raise EvidenceError('refuse to overwrite existing report; choose a new output path')
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids racing another analysis writer.
    with dest.open('x', encoding='utf-8') as fh:
        fh.write(serialized)
    print(f'Created new offline report: {dest}')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root', type=Path, default=Path('.'))
    ap.add_argument('--receipt-glob', required=True, help='Project-relative glob to episode.json receipts')
    ap.add_argument('--max-receipts', type=int, default=10000)
    ap.add_argument('--output', help='New JSON only under reports/; omit for stdout and zero writes')
    opts = ap.parse_args(argv)
    try:
        report = audit_project(opts.project_root, opts.receipt_glob, max_receipts=opts.max_receipts)
        _export(report, opts.project_root, opts.output)
        return 0
    except (EvidenceError, OSError, KeyError, TypeError, ValueError) as exc:
        print(f'REFUSED: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
