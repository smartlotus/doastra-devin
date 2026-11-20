"""Compare two evaluation node directories episode by episode.

Used to decide whether the batched N6c rollout is faithful to the batch-1 reference. For every
job key present in both sides it reports the recorded outcome and the largest physical deviation
over the common prefix of the two traces, plus the step at which they first part company. A
re-implementation bug shows up as immediate divergence with different actions; a legitimate
noise-realization change shows up as identical behaviour until contact chaos amplifies it.

Read-only on both runs; writes one JSON summary.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_node(node):
    out = {}
    for path in sorted((node / 'episodes').glob('*.json')):
        row = json.loads(path.read_text(encoding='utf-8-sig'))
        trace = node / row['trace'].replace('\\', '/')
        with np.load(trace) as arrays:
            out[row['key']] = (row, {k: arrays[k] for k in arrays.files})
    return out


def compare(key, a, b):
    (ar, aa), (br, ba) = a, b
    span = min(len(aa['dxy']), len(ba['dxy']))
    actions = min(len(aa['action_xy']), len(ba['action_xy']))
    dxy = np.abs(aa['dxy'][:span] - ba['dxy'][:span])
    block = np.linalg.norm(aa['block_xy'][:span] - ba['block_xy'][:span], axis=1)
    action_gap = (np.abs(aa['action_xy'][:actions] - ba['action_xy'][:actions]).max()
                  if actions else 0.0)
    first_diff = int(np.argmax(dxy > 1e-9)) if (dxy > 1e-9).any() else None
    return {'key': key[:12], 'compared_steps': span,
            'same_outcome': bool(ar['success'] == br['success'] and ar['steps'] == br['steps']),
            'a_success': bool(ar['success']), 'b_success': bool(br['success']),
            'a_steps': int(ar['steps']), 'b_steps': int(br['steps']),
            'max_dxy_gap': float(dxy.max()) if span else 0.0,
            'max_block_gap_m': float(block.max()) if span else 0.0,
            'max_action_gap': float(action_gap),
            'first_divergent_step': first_diff,
            'a_coverage_at_span': float(aa['coverage'][span - 1]),
            'b_coverage_at_span': float(ba['coverage'][span - 1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', type=Path, required=True, help='reference node dir (batch-1)')
    ap.add_argument('--b', type=Path, required=True, help='candidate node dir (batched)')
    ap.add_argument('--out', type=Path, default=ROOT / '.runtime/n6c_ab_check.json')
    args = ap.parse_args()
    a = load_node(args.a.resolve())
    b = load_node(args.b.resolve())
    shared = sorted(set(a) & set(b))
    rows = [compare(key, a[key], b[key]) for key in shared]
    summary = {'a': str(args.a), 'b': str(args.b), 'episodes_a': len(a), 'episodes_b': len(b),
               'episodes_compared': len(rows),
               'identical_action_prefix': sum(1 for r in rows if r['max_action_gap'] == 0.0),
               'same_outcome': sum(1 for r in rows if r['same_outcome']),
               'first_divergence_steps': sorted({r['first_divergent_step'] for r in rows}),
               'max_dxy_gap': max([r['max_dxy_gap'] for r in rows] or [0.0]),
               'max_action_gap': max([r['max_action_gap'] for r in rows] or [0.0]),
               'a_successes': sum(1 for r in rows if r['a_success']),
               'b_successes': sum(1 for r in rows if r['b_success']),
               'a_coverage_mean': round(float(np.mean([r['a_coverage_at_span'] for r in rows])), 4) if rows else None,
               'b_coverage_mean': round(float(np.mean([r['b_coverage_at_span'] for r in rows])), 4) if rows else None,
               'rows': rows}
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))
    for row in rows:
        print(f"  {row['key']} steps {row['a_steps']}/{row['b_steps']} succ "
              f"{row['a_success']}/{row['b_success']} maxΔdxy {row['max_dxy_gap']:.2e} "
              f"Δaction {row['max_action_gap']:.2e} firstΔ@{row['first_divergent_step']}")
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
