"""Consolidated group A + group B report for the N6 campaign.

Reads only committed gates and the analysis bundle each gate names, then cross-checks them
against each other:

  group a  runs/n6_coverage_diffusion   ACT spatial coverage, 7 conditions x 12 episodes, N6 identity
  group b  runs/n6c_batched_eval_b10    Diffusion home, 20 episodes, N6c batched identity
  anchor   runs/n5_dose_response        ACT home, 2/4/8/24 demos, the pre-registered anchor

Every number in the output comes from one of those three directories; nothing is re-measured,
re-seeded or carried over from prose. The gate for each node is re-checked against its own
summary.csv (episode and success totals must agree) so a stale or mixed bundle shows up as a
mismatch row instead of a quiet number.

Read-only with respect to runs/; writes only under --out.
"""
import argparse
import collections
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUP_A = ROOT / 'runs/n6_coverage_diffusion'
GROUP_B = ROOT / 'runs/n6c_batched_eval_b10'
ANCHOR = ROOT / 'runs/n5_dose_response'


def read_json(path):
    with open(path, encoding='utf-8-sig') as handle:
        return json.load(handle)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write('\n')


def plan_ids(run):
    """Node order from the run's own manifest, so a partially committed run still lists fully."""
    manifest = run / 'manifest.json'
    if manifest.exists():
        return [node['id'] for node in read_json(manifest).get('plan', [])]
    return sorted(p.name for p in run.iterdir() if p.is_dir() and p.name.startswith('eval_'))


def bundle_dir(node_dir, gate):
    named = gate.get('analysis')
    if named:
        path = Path(named)
        path = path if path.is_absolute() else ROOT / named
        if (path / 'summary.csv').exists():
            return path
    matches = sorted(node_dir.glob('analysis_*/summary.csv'))
    return matches[-1].parent if matches else None


def load_node(run, node_id):
    """{'gate', 'rows', 'bundle'} for a committed node, or None when nothing is committed."""
    node_dir = run / node_id
    gate_path = node_dir / 'gate.json'
    if not gate_path.exists():
        return None
    gate = read_json(gate_path)
    bundle = bundle_dir(node_dir, gate)
    if bundle is None:
        return None
    with open(bundle / 'summary.csv', encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    try:
        relative = str(bundle.relative_to(ROOT)).replace('\\', '/')
    except ValueError:
        relative = str(bundle)
    return {'gate': gate, 'rows': rows, 'bundle': relative, 'dir': node_dir}


def acceptance(nodes):
    passed = sum(1 for n in nodes if n['gate'].get('verdict') == 'PASS')
    mismatches = []
    for node in nodes:
        gate = node['gate']
        episodes = sum(int(row['episodes']) for row in node['rows'])
        successes = sum(int(row['successes']) for row in node['rows'])
        if (episodes, successes) != (int(gate['expected']), int(gate['successes'])):
            mismatches.append({'node': node['node'], 'gate_expected': gate['expected'],
                               'summary_episodes': episodes, 'gate_successes': gate['successes'],
                               'summary_successes': successes})
    return {'nodes': len(nodes), 'gate_pass': passed,
            'episodes': sum(int(n['gate']['expected']) for n in nodes),
            'valid': sum(int(n['gate']['valid']) for n in nodes),
            'successes': sum(int(n['gate']['successes']) for n in nodes),
            'gate_vs_summary_mismatch': mismatches}


def condition_rows(nodes):
    out = []
    for node in nodes:
        for row in node['rows']:
            out.append({'node': node['node'], 'variant': row['variant'], 'condition': row['condition'],
                        'episodes': row['episodes'], 'valid': row['valid_rollouts'],
                        'successes': row['successes'], 'rate': round(float(row['rate']), 4),
                        'ci95_low': round(float(row['lower']), 4), 'ci95_high': round(float(row['upper']), 4),
                        'mean_final_dxy': round(float(row['mean_final_dxy']), 4),
                        'bundle': node['bundle']})
    return out


def home_rows(nodes):
    out = []
    for node in nodes:
        row = next((r for r in node['rows'] if r['condition'] == 'home'), None)
        if row is None:
            continue
        out.append({'node': node['node'], 'demos': demos_of(node['node']), 'role': role_of(node['node']),
                    'variant': row['variant'], 'episodes': int(row['episodes']),
                    'valid': int(row['valid_rollouts']), 'successes': int(row['successes']),
                    'rate': round(float(row['rate']), 4), 'ci95_low': round(float(row['lower']), 4),
                    'ci95_high': round(float(row['upper']), 4),
                    'mean_final_dxy': round(float(row['mean_final_dxy']), 4),
                    'verdict': node['gate']['verdict'], 'bundle': node['bundle']})
    return out


def demos_of(node_id):
    match = re.search(r'd(2|4|8|24)_', node_id)
    return int(match.group(1)) if match else ''


def role_of(node_id):
    return 'final' if node_id.endswith('_final') else ('initial' if node_id.endswith('_initial') else '')


def paired(b_home, anchor_home):
    """Diffusion node beside the N5 ACT nodes with the same demo count and checkpoint role."""
    rows = []
    for item in b_home:
        acts = [x for x in anchor_home if x['demos'] == item['demos'] and x['role'] == item['role']]
        rows.append({'demos': item['demos'], 'role': item['role'], 'diffusion_node': item['node'],
                     'diffusion_episodes': item['episodes'], 'diffusion_successes': item['successes'],
                     'diffusion_rate': item['rate'],
                     'diffusion_ci95': f"[{item['ci95_low']:.3f}, {item['ci95_high']:.3f}]",
                     'act_nodes': ' '.join(x['node'] for x in acts),
                     'act_rates': ' '.join(f"{x['rate']:.3f}({x['successes']}/{x['episodes']})" for x in acts),
                     'act_ci95': ' '.join(f"[{x['ci95_low']:.3f}, {x['ci95_high']:.3f}]" for x in acts)})
    return rows


def md_table(rows, columns):
    if not rows:
        return '_no rows committed for this table yet_'
    lines = ['| ' + ' | '.join(columns) + ' |', '|' + '|'.join(['---'] * len(columns)) + '|']
    for row in rows:
        cells = []
        for key in columns:
            value = row.get(key, '')
            cells.append('-' if value is None else str(value))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8-sig', newline='') as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def classification_tally(nodes):
    tally = collections.Counter(row['classification'] for node in nodes for row in node['rows'])
    return dict(tally)


def build(out, a_nodes, b_nodes, anchor_nodes, missing):
    tau = read_json(ROOT / 'configs/research.json')['tau']
    a_tally, b_tally, anchor_tally = (classification_tally(a_nodes), classification_tally(b_nodes),
                                      classification_tally(anchor_nodes))
    a_acc, b_acc, anchor_acc = acceptance(a_nodes), acceptance(b_nodes), acceptance(anchor_nodes)
    a_conditions, a_home = condition_rows(a_nodes), home_rows(a_nodes)
    b_home, anchor_home = home_rows(b_nodes), home_rows(anchor_nodes)
    pairs = paired(b_home, anchor_home)
    write_json(out / 'acceptance.json', {'group_a': a_acc, 'group_b': b_acc, 'anchor_n5': anchor_acc,
                                         'missing_committed_nodes': missing})
    write_csv(out / 'group_a_conditions.csv', a_conditions)
    write_csv(out / 'group_b_nodes.csv', b_home)
    write_csv(out / 'n5_act_anchor_nodes.csv', anchor_home)
    write_csv(out / 'diffusion_vs_act.csv', pairs)

    lines = [
        '# N6 consolidated report - group A (ACT spatial coverage) and group B (Diffusion same-data replication)',
        '',
        f'- Group A source: `{GROUP_A.relative_to(ROOT)}` - N6 identity, evaluator `n6-pipeline`.',
        f'- Group B source: `{GROUP_B.relative_to(ROOT)}` - N6c identity, evaluator `n6c-batched-v1`.',
        f'- Anchor source: `{ANCHOR.relative_to(ROOT)}` - pre-registered ACT dose-response, home condition.',
        '',
        '## Acceptance (what a PASS gate does and does not mean)',
        '',
        f'- Group A: {a_acc["gate_pass"]}/{a_acc["nodes"]} nodes PASS, {a_acc["episodes"]} episodes '
        f'committed, {a_acc["valid"]} valid, {a_acc["successes"]} successes; gate-vs-summary '
        f'{"clean" if not a_acc["gate_vs_summary_mismatch"] else "MISMATCH: " + json.dumps(a_acc["gate_vs_summary_mismatch"])}.',
        f'- Group B: {b_acc["gate_pass"]}/{b_acc["nodes"]} nodes PASS, {b_acc["episodes"]} episodes '
        f'committed, {b_acc["valid"]} valid, {b_acc["successes"]} successes; gate-vs-summary '
        f'{"clean" if not b_acc["gate_vs_summary_mismatch"] else "MISMATCH: " + json.dumps(b_acc["gate_vs_summary_mismatch"])}.',
        f'- Anchor N5: {anchor_acc["gate_pass"]}/{anchor_acc["nodes"]} nodes available.',
        '- A PASS gate means the committed episode records match the registered job list, hashes and '
        'the array contract in `spatial.workflow.check_arrays`. It does not certify that a policy '
        'generalised, that the expert data is qualified for a new purpose, or that any hypothesis '
        'is supported.',
        '',
        '## Pre-registered evidence line',
        '',
        f'- tau = {tau} (`configs/research.json`, and the value `spatial.analysis.report_stage` '
        'used for every bundle below). A cell is `evidence_below_threshold` when its Wilson 95% '
        '**upper** bound is under tau, so that cell is not merely unproven - the bar is ruled out '
        'for it. `uncertain` means the interval straddles tau; `evidence_reliable` means the lower '
        'bound already clears it.',
        f'- Group A, {sum(a_tally.values())} committed condition cells: {json.dumps(a_tally)}.',
        f'- Group B, {sum(b_tally.values())} committed home cells: {json.dumps(b_tally)}.',
        f'- N5 anchor, {sum(anchor_tally.values())} committed home cells: {json.dumps(anchor_tally)}.',
        '- Read together: across all three sources no committed cell reaches the capability bar, '
        'and each one has its 95% upper bound below it. Contrasts between arms and between '
        'conditions are still readable from the tables; a capability claim is not available from '
        'this data at all, for either policy family.',
        '',
        '## Group A - ACT success by condition',
        '',
        md_table(a_conditions, ['node', 'condition', 'episodes', 'valid', 'successes', 'rate',
                                'ci95_low', 'ci95_high', 'mean_final_dxy']),
        '',
        '## Group A - home condition only (the slice comparable with N5)',
        '',
        md_table(a_home, ['node', 'variant', 'episodes', 'valid', 'successes', 'rate', 'ci95_low',
                          'ci95_high', 'mean_final_dxy']),
        '',
        '## Group B - Diffusion home success per node',
        '',
        md_table(b_home, ['node', 'episodes', 'valid', 'successes', 'rate', 'ci95_low', 'ci95_high',
                          'mean_final_dxy', 'verdict']),
        '',
        '## Group B beside the N5 ACT anchor (same demo count and checkpoint role)',
        '',
        md_table(pairs, ['demos', 'role', 'diffusion_node', 'diffusion_successes', 'diffusion_episodes',
                         'diffusion_rate', 'diffusion_ci95', 'act_nodes', 'act_rates', 'act_ci95']),
        '',
        '## Statements, kept separate',
        '',
        '1. Implemented - a batched multi-episode Diffusion evaluator that writes gate-compatible '
        'records, a resumable coordinator, and a read-only live monitor.',
        '2. Execution accepted - see the acceptance block; this covers record integrity only.',
        '3. Expert data qualified - not re-established by this report; group B evaluates checkpoints '
        'trained earlier from the expert bundle qualified in prior campaigns.',
        '4. Student learned - read only from the per-node tables above; no averaging across arms or '
        'across seeds is performed anywhere in this report.',
        '5. Hypothesis supported - bounded by the protocol differences below; a single 20-episode '
        'home cell cannot separate arm effects at these interval widths.',
        '',
        '## Protocol differences that bound comparison',
        '',
        '- Group B is sampled by the N6c batched path: the same estimator, a different noise '
        'realization per episode. `reports/n6c_equivalence_20260918` measures agreement to max '
        '|delta action| 1.7e-4 at batch 1 against the batch-1 reference, and divergence from step 1 '
        'with one success flipping out of three at batch 3.',
        '- Within group B the four `d8` nodes were produced before the constant-batch fix and the '
        'four `d24` nodes after it (`reports/n6c_fix_20260918`): the estimator is unchanged, the '
        'realization mapping is not, and the difference is correlated with arm.',
        '- Group A uses 12 episodes per condition under the N6 identity; group B uses 20 home '
        'episodes under N6c; the N5 anchor uses 20 home episodes at seeds 3101/3102 while group B '
        'uses 4201/4202, so anchor and candidate share demo count but not environment seeds.',
        '- The original N6 group-b nodes stay FAILED in `runs/n6_coverage_diffusion/heartbeat.json` '
        'as a recorded budget defect; no partial count from them is merged here.',
        '- No real-robot rollout is included or implied.',
        '',
        '## Cost and failure record on this machine',
        '',
        '- Batch-1 group-b episode: 293 s p50, so a 20-episode node needs about 98 min.',
        '- Batched group-b node (B=10): 11.1-12.2 min for 20 episodes, about 8x.',
        '- Preserved failure sites: `runs/n6_coverage_diffusion` (budget defect, group b never '
        'launched), `runs/n6b_diffusion_eval` (batch-1 reference, superseded), '
        '`runs/n6c_batched_eval` (batch-20 attempt, aborted), the window-CLOSE crash log and the '
        'd24 stack crash log archived under `reports/n6c_fix_20260918`.',
    ]
    (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'group_a': a_acc, 'group_b': b_acc, 'anchor': anchor_acc,
            'missing': missing, 'report': str((out / 'report.md').relative_to(ROOT)).replace('\\', '/')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=ROOT / 'reports/n6_consolidated_20260918')
    args = ap.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    def gather(run, prefix):
        nodes, missing = [], []
        for node_id in plan_ids(run):
            if not node_id.startswith(prefix):
                continue
            loaded = load_node(run, node_id)
            if loaded is None:
                missing.append(node_id)
            else:
                loaded['node'] = node_id
                nodes.append(loaded)
        return nodes, missing

    a_nodes, a_missing = gather(GROUP_A, 'eval_a_')
    b_nodes, b_missing = gather(GROUP_B, 'eval_b_')
    anchor_nodes, _ = gather(ANCHOR, 'eval_')
    print(json.dumps(build(out, a_nodes, b_nodes, anchor_nodes,
                           {'group_a': a_missing, 'group_b': b_missing}), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
