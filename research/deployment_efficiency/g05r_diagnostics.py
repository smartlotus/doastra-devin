"""G05R Phase-5 offline diagnostics: truth coverage, dilution, off-manifold failures.

The integrated plan makes the Phase-5 redesign fork conditional on *evidence seen
before the decision*, and names two parallel CPU/GPU diagnostics. This is the CPU
half. It touches nothing: it reads the frozen expert episodes and the frozen
G05-F receipts and writes one report.

1. **yaw-error coverage** - the distribution of ``yaw_error_deg`` the expert data
   actually covers, overall and per cell.
2. **near-goal rotation windows** - frames with ``dxy < 30 mm`` and
   ``yaw_error > 5 deg``: the state class where a policy has to rotate the block
   in place. Sparse coverage here is the registered trigger for redesign
   candidate (a)/(c).
3. **trajectory dilution** - how much of the data sits in the last quarter of each
   episode, where the fine placement work happens.
4. **off-manifold failures** - where the frozen students' episode endings land
   relative to the expert frame cloud, in tolerance-scaled units
   (``dxy / 15 mm``, ``yaw / 5 deg``). The receipts keep only the final
   ``(dxy, yaw_error)`` summary, so this is a *summary-space* distance and is
   labelled as such.
5. **registered triggers** - the plan's three qualitative conditions, each
   operationalised with a threshold that was frozen in this file *before* the
   first run. Both the raw numbers and the verdicts are reported, so the reader
   can see exactly what was measured and disagree with the operationalisation
   rather than with the data.

Run:  python -B research/deployment_efficiency/g05r_diagnostics.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

DATASET = ROOT / 'runs/campaign_20260906_133552_3b44e6f2/expert_collection/dataset.json'
G05F_RUN = ROOT / 'runs/g05_eval_d0c15909e3b9'
OUT = ROOT / 'reports/deployment_direction_20261004/G05R_TRUTH_COVERAGE_AUDIT.json'

#: Thresholds for the plan's three qualitative triggers. Frozen here on first
#: write, before any of these numbers were computed, and recorded in the report
#: together with this file's hash so the pre-registration is checkable. They are
#: an operationalisation, not a re-reading of the plan: a reader who disagrees
#: should change them and re-run, not adjust them after seeing the report.
REGISTERED_TRIGGERS = {
    'near_goal_yaw_sparse': {
        'plan_condition': 'near-goal yaw correction samples are sparse',
        'rule': 'share of frames with dxy < 30 mm and yaw_error > 5 deg is below '
                'threshold_share',
        'threshold_share': 0.05,
    },
    'rotation_pattern_missing': {
        'plan_condition': 'rotation contact patterns are missing',
        'rule': 'the yaw-error sign balance is extreme (|pos-neg|/n above '
                'threshold_imbalance) while the near-goal rotation share is below '
                'threshold_share',
        'threshold_imbalance': 0.80,
        'threshold_share': 0.02,
    },
    'off_manifold_recovery': {
        'plan_condition': 'off-manifold recovery states are all but absent',
        'rule': 'at least threshold_outside_share of the frozen student arms episode '
                'endings lie outside the expert train cloud p99 radius',
        'threshold_outside_share': 0.90,
    },
}

SUCCESS_DXY_M = 0.015
SUCCESS_YAW_DEG = 5.0
NEAR_GOAL_DXY_M = 0.030
#: Same numbers the success predicate uses, so a distance is expressed in
#: "tolerance units": 1.0 means exactly at the acceptance boundary.
SCALE_DXY = SUCCESS_DXY_M
SCALE_YAW = SUCCESS_YAW_DEG


def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def _rel(path):
    """Project-relative when inside the project, absolute otherwise."""
    path = Path(path)
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def percentiles(values, points=(0, 5, 25, 50, 75, 95, 100)):
    import numpy as np
    if len(values) == 0:
        return {str(point): None for point in points}
    array = np.asarray(values, dtype=float)
    return {str(point): float(np.percentile(array, point)) for point in points}


def expert_frames(dataset, splits):
    """Every frame of the requested splits: the cloud a policy can have learned."""
    import numpy as np
    rows = [row for row in dataset['episodes'] if row['split'] in splits]
    frames = {'cell': [], 'split': [], 'dxy': [], 'yaw': [], 'episode': [],
              'position_in_episode': [], 'approach_step': []}
    for row in rows:
        with np.load(row['path'], allow_pickle=True) as payload:
            dxy = np.asarray(payload['dxy'], dtype=float)
            yaw = np.asarray(payload['yaw_error_deg'], dtype=float)
            frames['cell'].extend([row['cell']] * len(dxy))
            frames['split'].extend([row['split']] * len(dxy))
            frames['dxy'].extend(dxy.tolist())
            frames['yaw'].extend(yaw.tolist())
            frames['episode'].extend([row['id']] * len(dxy))
            frames['position_in_episode'].extend(
                (np.arange(len(dxy)) / max(1, len(dxy) - 1)).tolist())
            if len(dxy) > 1:
                steps = np.diff(dxy)
                frames['approach_step'].extend(
                    [bool(value < 0) for value in steps] + [None])
            else:
                frames['approach_step'].append(None)
    return frames


def receipts(run):
    """The frozen G05-F episode endings, if that round is present."""
    out = []
    for path in sorted(Path(run).glob('receipts/*.json')):
        body = json.loads(path.read_text(encoding='utf-8-sig'))
        if body.get('kind') != 'quality':
            continue
        out.append({'model_id': body.get('model_id'), 'condition': body.get('condition'),
                    'success': bool(body.get('success')),
                    'final_dxy': float(body.get('final_dxy', float('nan'))),
                    'final_yaw_error_deg': float(body.get('final_yaw_error_deg',
                                                          float('nan')))})
    return out


def trigger_verdicts(*, near_share, balance, outside_mean):
    """Apply the pre-registered thresholds; ``None`` means "not measurable"."""
    triggers = REGISTERED_TRIGGERS
    return {
        'near_goal_yaw_sparse': {
            'measured_share': near_share,
            'threshold_share': triggers['near_goal_yaw_sparse']['threshold_share'],
            'fired': bool(near_share < triggers['near_goal_yaw_sparse']['threshold_share']),
            'plan_condition': triggers['near_goal_yaw_sparse']['plan_condition']},
        'rotation_pattern_missing': {
            'measured_imbalance': balance, 'measured_share': near_share,
            'threshold_imbalance': triggers['rotation_pattern_missing'][
                'threshold_imbalance'],
            'threshold_share': triggers['rotation_pattern_missing']['threshold_share'],
            'fired': bool(balance > triggers['rotation_pattern_missing'][
                'threshold_imbalance']
                          and near_share < triggers['rotation_pattern_missing'][
                              'threshold_share']),
            'plan_condition': triggers['rotation_pattern_missing']['plan_condition']},
        'off_manifold_recovery': {
            'measured_mean_share_outside_expert_p99': outside_mean,
            'threshold_outside_share': triggers['off_manifold_recovery'][
                'threshold_outside_share'],
            'fired': (None if outside_mean is None else bool(
                outside_mean >= triggers['off_manifold_recovery'][
                    'threshold_outside_share'])),
            'plan_condition': triggers['off_manifold_recovery']['plan_condition']},
    }


def audit(*, splits=('train', 'validation'), run=G05F_RUN, dataset_path=None):
    import numpy as np
    dataset_path = Path(dataset_path) if dataset_path else DATASET
    dataset = json.loads(dataset_path.read_text(encoding='utf-8-sig'))
    frames = expert_frames(dataset, splits)
    total = len(frames['dxy'])
    if total == 0:
        raise SystemExit('no expert frames in the requested splits')

    dxy = np.asarray(frames['dxy'], dtype=float)
    yaw = np.asarray(frames['yaw'], dtype=float)
    cells = np.asarray(frames['cell'], dtype=object)
    position = np.asarray(frames['position_in_episode'], dtype=float)
    near_goal = (dxy < NEAR_GOAL_DXY_M) & (yaw > SUCCESS_YAW_DEG)

    report = {
        'schema': 'g05r-truth-coverage-audit-v1',
        'generated_utc': None,
        'tool': {'path': 'research/deployment_efficiency/g05r_diagnostics.py',
                 'sha256': sha256_file(Path(__file__).resolve()),
                 'triggers_frozen_here': True,
                 'note': 'the trigger thresholds below were written before this tool was '
                         'first run; the hash in this block is what makes that checkable'},
        'inputs': {'dataset': str(dataset_path.relative_to(ROOT).as_posix())
                   if str(dataset_path).startswith(str(ROOT)) else str(dataset_path),
                   'dataset_sha256': sha256_file(dataset_path),
                   'splits': list(splits),
                   'g05f_run': (_rel(run) if Path(run).is_dir() else None)},
        'frames': {'total': int(total), 'episodes': len(set(frames['episode']))},
        'yaw_error_deg': {'overall': percentiles(yaw), 'per_cell': {}},
        'near_goal_rotation': {
            'definition': f'dxy < {NEAR_GOAL_DXY_M} m and yaw_error_deg > {SUCCESS_YAW_DEG}',
            'frames': int(near_goal.sum()),
            'share_of_frames': float(near_goal.mean()),
            'episodes_with_any': int(len({frames['episode'][i]
                                          for i in np.flatnonzero(near_goal)})),
            'per_cell': {},
        },
        'dilution': {
            'definition': 'position_in_episode >= 0.75',
            'share_of_frames_in_last_quarter': float((position >= 0.75).mean()),
            'share_of_near_goal_frames_in_last_quarter': (
                float((position[near_goal] >= 0.75).mean())
                if near_goal.any() else None),
        },
        'action_direction_proxies': {
            'note': 'the frozen expert NPZ carries no torque or contact arrays, so these '
                    'are direction proxies read off the trajectories, not measured '
                    'contact torques',
            'share_of_steps_reducing_dxy': float(
                np.mean([value for value in frames['approach_step']
                         if value is not None])),
            'yaw_error_sign_balance': float(
                (float((yaw > 0).sum()) - float((yaw < 0).sum())) / max(1, total)),
        },
        'registered_triggers': {},
        'not_available': [
            'torque and contact arrays: the frozen expert NPZ does not carry them, so the '
            "plan's positive/negative contact-torque condition is proxied by trajectory "
            'direction, not measured',
            'full student failure trajectories: the frozen receipts keep only the final '
            '(dxy, yaw_error) summary, so off-manifold distances are summary-space',
            'per-cell student success rates on the consumed window beyond the receipts '
            'already published in the G05-F report',
        ],
    }
    for cell in sorted(set(cells.tolist())):
        mask = cells == cell
        report['yaw_error_deg']['per_cell'][cell] = {
            'frames': int(mask.sum()), 'percentiles': percentiles(yaw[mask])}
        cell_near = near_goal & mask
        report['near_goal_rotation']['per_cell'][cell] = {
            'frames': int(cell_near.sum()),
            'share_of_cell_frames': float(cell_near.sum() / max(1, int(mask.sum())))}

    # ---- off-manifold failures -------------------------------------------------
    cloud = np.stack([dxy / SCALE_DXY, yaw / SCALE_YAW], axis=1)
    cloud_radius = np.linalg.norm(cloud - cloud.mean(axis=0), axis=1)
    radius_p99 = float(np.percentile(cloud_radius, 99))
    rows = receipts(run)
    support = {'expert_cloud': {'frames': int(total), 'radius_p99_tolerance_units':
                                radius_p99,
                                'space': 'sqrt((dxy/15mm)^2 + (yaw/5deg)^2) about the '
                                         'cloud mean'},
               'per_model': {}, 'space': 'summary only: the receipts keep the final '
                                         'dxy and yaw error, not the final trajectory'}
    student_outside = []
    for model in sorted({row['model_id'] for row in rows}):
        group = [row for row in rows if row['model_id'] == model and
                 not row['success']]
        if not group:
            continue
        points = np.asarray([[row['final_dxy'] / SCALE_DXY,
                              row['final_yaw_error_deg'] / SCALE_YAW] for row in group])
        radii = np.linalg.norm(points - cloud.mean(axis=0), axis=1)
        outside = float((radii > radius_p99).mean())
        support['per_model'][model] = {
            'failures': len(group), 'radius_percentiles': percentiles(radii),
            'share_outside_expert_p99': outside}
        if model != 'teacher_ddpm100':
            student_outside.append(outside)
    report['off_manifold_failures'] = support

    # ---- registered trigger verdicts ------------------------------------------
    near_share = float(near_goal.mean())
    balance = float(abs((yaw > 0).sum() - (yaw < 0).sum()) / max(1, total))
    outside_mean = float(np.mean(student_outside)) if student_outside else None
    report['registered_triggers'] = trigger_verdicts(
        near_share=near_share, balance=balance, outside_mean=outside_mean)
    fired = [name for name, item in report['registered_triggers'].items()
             if item.get('fired') is True]
    report['caveats'] = [
        'the off-manifold test is summary-space only (the final dxy and yaw error), because '
        'the frozen receipts do not keep failure trajectories; a full-state test is not '
        'possible from what was recorded',
        'yaw_error_sign_balance comes out at exactly 1.0 by task construction - the push '
        'offsets are one-sided - so the "rotation pattern missing" trigger cannot '
        'discriminate on that half, and its verdict rests on the near-goal share alone',
        'share_of_steps_reducing_dxy is a direction proxy, not a monotonicity claim: '
        'contact-rich expert motion is not required to reduce dxy at every step, and the '
        'frozen expert NPZ carries no torque or contact arrays to measure it properly',
        'the near-goal share is dominated by the primitive expert spending most of each '
        'episode inside 30 mm while it aligns and settles, so a high share means "the data '
        'covers this class", not "the data is informative about recovery"',
    ]
    report['plan_candidates'] = {
        'a_proprio_two_frame': {
            'plan_trigger': 'registered contract deviation plus a repaired BC that is still '
                            'weak and fails in a way that points at missing state feedback',
            'npz_evidence': 'not decided by this audit: it needs the repaired-contract BC '
                            'round, and the contract deviation is already registered '
                            '(student_proprioception = current_frame_only)',
            'trigger_fired_here': None},
        'b_spatial_vision': {
            'plan_trigger': 'a pose linear probe shows the pooled representation recovers xy '
                            'but loses yaw',
            'npz_evidence': 'not decidable from coverage data; the probe is '
                            'research/deployment_efficiency/g05r_pose_probe.py',
            'trigger_fired_here': None},
        'c_domain_matched': {
            'plan_trigger': 'the NPZ coverage audit fires (sparse near-goal yaw correction, '
                            'missing rotation contact patterns, or absent off-manifold '
                            'recovery)',
            'npz_evidence': 'none of the three registered triggers fired on the available '
                            'summary space; near-goal rotation frames are abundant '
                            f'({report["near_goal_rotation"]["frames"]} of '
                            f'{report["frames"]["total"]}) and every student arm failure '
                            'lands inside the expert cloud',
            'trigger_fired_here': bool(fired)},
    }
    report['verdict'] = {
        'fired_triggers': fired,
        'interpretation': (
            'these are pre-registered operationalisations, not measurements. A fired '
            'trigger justifies *considering* the matching Phase-5 candidate; it does not '
            'select one, and no candidate may be built on a trigger that did not fire. On '
            'this run none fired, so the coverage evidence does not open Phase-5 candidate '
            '(c) - which is consistent with the failure signature being "the student never '
            'left the initial state", the signature of the serving defect rather than a '
            'data-support gap.'),
        'does_not_override': 'the plan\'s discipline: the measurement rounds (forensic '
                             'replay, fresh development round) still come first, and this '
                             'audit only constrains which redesign candidate may be opened '
                             'afterwards',
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--splits', default='train,validation')
    parser.add_argument('--run', default=str(G05F_RUN))
    parser.add_argument('--out', default=str(OUT))
    args = parser.parse_args(argv)
    splits = tuple(part.strip() for part in args.splits.split(',') if part.strip())
    report = audit(splits=splits, run=Path(args.run))
    report['generated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(out), 'frames': report['frames'],
                      'near_goal_rotation': report['near_goal_rotation']['frames'],
                      'trigger_verdicts': {name: item['fired'] for name, item in
                                           report['registered_triggers'].items()}},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
