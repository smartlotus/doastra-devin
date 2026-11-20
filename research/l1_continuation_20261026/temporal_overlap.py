"""Read-only D1a saved-state diagnostic; no environment or policy imports."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports/l1_continuation_20261026'
RUN = ROOT / 'runs/d1a_fixed_teacher_screen_v2_20261019'


def classify(dxy, yaw):
    dxy, yaw = np.asarray(dxy), np.asarray(yaw)
    if dxy.ndim != 1 or dxy.shape != yaw.shape or not len(dxy):
        raise ValueError('equal nonempty one-dimensional traces required')
    if not np.isfinite(dxy).all() or not np.isfinite(yaw).all():
        raise ValueError('nonfinite evidence')
    pos, angle = dxy <= .015, yaw <= 5
    joint = pos & angle
    category = ('joint_success' if joint.any() else
                'position_never_reached' if not pos.any() else
                'orientation_never_reached' if not angle.any() else
                'separate_threshold_hits_without_overlap')
    def first(mask):
        indices = np.flatnonzero(mask)
        return int(indices[0]) if len(indices) else None
    return dict(category=category, position_hit=bool(pos.any()),
                orientation_hit=bool(angle.any()), success=bool(joint.any()),
                first_position=first(pos), first_orientation=first(angle),
                first_joint=first(joint), position_samples=int(pos.sum()),
                orientation_samples=int(angle.sum()), joint_samples=int(joint.sum()),
                yaw_min_at_position=float(yaw[pos].min()) if pos.any() else None,
                distance_min_at_orientation_mm=float(dxy[angle].min()*1000) if angle.any() else None)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute():
    contract_path = ROOT / 'plans/20261019_d1a_teacher_screen_v2/CONTRACT.json'
    contract = json.loads(contract_path.read_text(encoding='utf-8'))
    budget_path = RUN / 'BUDGET.json'
    budget = json.loads(budget_path.read_text(encoding='utf-8'))
    manifest = {str(p.relative_to(ROOT)): sha(p) for p in (contract_path, budget_path)}
    rows = []
    for unit in contract['units']:
        receipt_path = Path(budget['committed_units'][unit['key']]['path'])
        receipt_path.resolve().relative_to(RUN.resolve())
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        archive = receipt_path.with_suffix('.npz')
        digest = sha(archive)
        if digest != receipt['arrays_sha256']:
            raise ValueError('array digest mismatch')
        manifest[str(receipt_path.relative_to(ROOT))] = sha(receipt_path)
        manifest[str(archive.relative_to(ROOT))] = digest
        saved = receipt['row']
        if not saved['valid'] or saved['initial_success'] or saved['key'] != unit['key']:
            raise ValueError('invalid/mismatched unit')
        with np.load(archive, allow_pickle=False) as arrays:
            result = classify(arrays['dxy'], arrays['yaw_error_deg'])
            if len(arrays['dxy']) != saved['steps'] + 1 or result['success'] != saved['success']:
                raise ValueError('trace/receipt mismatch')
        rows.append(dict(key=unit['key'], root=unit['root'], condition=unit['condition']['id'], **result))
    if len(rows) != 20 or len({r['key'] for r in rows}) != 20:
        raise ValueError('expected exact 20 unique units')
    groups = {}
    for scope in ['all', 'home', 'shifted']:
        subset = [r for r in rows if scope == 'all' or (r['condition'] == 'home') == (scope == 'home')]
        groups[scope] = dict(n=len(subset), categories={c: sum(r['category'] == c for r in subset) for c in sorted({r['category'] for r in rows})})
    roots = sorted({r['root'] for r in rows})
    paired = []
    for root in roots:
        home = next(r for r in rows if r['root'] == root and r['condition'] == 'home')
        shift = [r for r in rows if r['root'] == root and r['condition'] != 'home']
        paired.append(dict(root=root, home_success=home['success'], shifted_successes=sum(r['success'] for r in shift), shifted_n=len(shift)))
    return rows, dict(status='CPU_REANALYSIS_COMPLETE', groups=groups, root_pairs=paired,
                      independent_root_count=len(roots), source_sha256=manifest,
                      scientific_scope='Previously opened teacher trajectories only; no new student, causal, independent confirmation or admission claim')


if __name__ == '__main__':
    rows, summary = compute()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'TEMPORAL_OVERLAP_001.csv').open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (OUT/'TEMPORAL_OVERLAP_001.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2); f.write('\n')
    print(json.dumps({'groups': summary['groups'], 'root_pairs': summary['root_pairs']}))
