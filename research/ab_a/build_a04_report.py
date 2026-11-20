"""Build compact A04 outcome tables and a paired-label figure after acceptance."""
import argparse
import csv
import json
from pathlib import Path

from .a04_analysis import analyze


def build(frozen, accepted, output):
    assessment = analyze(frozen, accepted)
    spec, result = frozen['spec'], accepted['result']
    if output.exists():
        raise FileExistsError('Preserve the prior report and use a new output directory')
    output.mkdir(parents=True)
    roots = {root['root_id']: root for root in spec['roots']}
    rows = result['pair_labels']['rows']
    fields = ('order', 'cut_id', 'root_id', 'condition', 'head', 'control', 'label',
              'continue_status', 'replace_status', 'continue_controls', 'replace_controls', 'missing_reasons')
    with (output/'A04_PAIRED_OUTCOMES.csv').open('x', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            slot = row['slot']
            record = {key: slot[key] for key in ('order', 'cut_id', 'root_id', 'head', 'control')}
            record.update(condition=roots[slot['root_id']]['condition'], label=row['label'],
                          missing_reasons=';'.join(row['missing_reasons']))
            for action in ('continue', 'replace'):
                branch = row['branches'][action]
                record[action+'_status'] = branch['status']
                record[action+'_controls'] = branch.get('completed_controls')
            writer.writerow(record)
    (output/'A04_ANALYSIS.json').write_text(json.dumps(assessment, separators=(',', ':'), allow_nan=False)+'\n', encoding='utf8')
    plot_labels(spec, rows, output/'A04_PAIRED_LABELS.png')
    threshold = assessment['threshold_assessment']
    if threshold is not None:
        with (output/'A04_VALIDATION_SCORES.csv').open('x', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=('seed', 'cut_id', 'target', 'score', 'threshold', 'replace'))
            writer.writeheader()
            for endpoint in result['training']['endpoints']:
                for row in endpoint['validation']:
                    writer.writerow(dict(seed=endpoint['seed'], **row, threshold=threshold['threshold'],
                                         replace=row['score'] > threshold['threshold']))
    report = ['# A04 paired continuation and gate fitting', '',
        f"The immutable run `{spec['run_id']}` has disposition **{assessment['status']}**.", '',
        'The finite experiment sampled two predetermined clock positions from each of 16 training roots. It compared one initial CONTINUE versus REPLACE action from the same restored native state, then used a common query schedule on each branch\'s own observations until native full success, valid policy failure or the original deadline.', '',
        'The target is success(REPLACE) minus success(CONTINUE). A tie remains zero; missing and technical outcomes remain in the 32-slot denominator. The two cuts from a root are dependent observations. These training-root labels are not independent reset-level confirmation.', '',
        '![All scheduled paired labels](A04_PAIRED_LABELS.png)', '',
        '| Paired target | Count |', '|---|---:|']
    for key, label in (('-1', 'CONTINUE succeeds / REPLACE fails'), ('0', 'Equal full-task outcomes'),
                       ('1', 'REPLACE succeeds / CONTINUE fails'), ('None', 'Missing paired label')):
        report.append(f"| {label} | {assessment['labels'][key]} |")
    report += ['', '## Frozen development routing rule', '',
        'At least one nonzero label is required in each root-grouped split. Each trained seed must beat the zero predictor in validation MSE. A common threshold is selected from -1 to 1 in steps of 0.1 by mean paired validation gain across both seeds, breaking ties toward the largest threshold. Both seeds must have positive validation gain and disagree on at most 25% of validation decisions. This is a development routing rule, not an efficacy test.', '',
        f"Reason: {assessment['reason'] if 'reason' in assessment else 'The run is incomplete; reconcile its existing evidence.'}", '']
    if threshold is not None:
        report += [f"Selected threshold: {threshold['threshold']}. Zero-predictor MSE: {threshold['zero_predictor_mse']:.6g}.", '',
            '| Seed | Validation MSE | Paired validation gain |', '|---|---:|---:|']
        for seed, mse, gain in zip(spec['training']['seeds'], threshold['seed_validation_mse'],
                                   threshold['seed_paired_validation_gain'], strict=True):
            report.append(f'| {seed} | {mse:.6g} | {gain:.6g} |')
        report += ['', f"Seed action disagreement fraction: {threshold['validation_action_disagreement_fraction']:.6g}.", '']
    counts = result['counts']['counts'] if result.get('counts') else None
    report += ['## Costs and durable evidence', '',
        f"Formal activity: {result['active_seconds']:.3f} seconds; frozen allocation: {spec['active_seconds']} seconds. The full qualification reservation remains separate in the same original four-hour stage budget.", '']
    if counts:
        report += ['| Resource | Recorded | Frozen formal cap |', '|---|---:|---:|']
        for key, value in counts.items():
            report.append(f"| {key} | {value} | {spec['limits'][key]} |")
    archive = accepted['archive']
    report += ['', f"Drive object `{archive['file_id']}` passed full {archive['bytes']:,}-byte readback with SHA-256 `{archive['sha256']}`. The archive contains the complete process evidence and available optimizer recovery state; the host retains compact receipts and results.", '',
        '## Interpretation and remaining scope', '',
        'Local paired effects may be mediated by action scale or direction. They do not establish that repeated learned intervention improves a complete rollout from reset. Fit loss and matching optimizer endpoints establish execution, not policy effectiveness. All ties or unstable labels are INCONCLUSIVE without outcome-driven supplementary collection. A05 evaluation is not admitted by this report; strong baselines, including any explicitly qualified BCP adaptation, remain separate prerequisites.', '']
    (output/'A04_REPORT.md').write_text('\n'.join(report), encoding='utf8')
    return assessment


def plot_labels(spec, rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    palette = {-1: '#264653', 0: '#dbe2e7', 1: '#c6772f', None: '#fafafa'}
    figure, axis = plt.subplots(figsize=(8, 7), constrained_layout=True)
    positions = {root['root_id']: index for index, root in enumerate(spec['roots'])}
    controls = sorted({slot['control'] for slot in spec['slots']})
    for row in rows:
        x, y = controls.index(row['slot']['control']), positions[row['slot']['root_id']]
        label = row['label']
        axis.add_patch(Rectangle((x-.45, y-.43), .9, .86, facecolor=palette[label], edgecolor='#ffffff'))
        axis.text(x, y, 'NA' if label is None else f'{label:+d}', ha='center', va='center',
                  color='white' if label in (-1, 1) else '#33434d', fontsize=11)
    axis.set_xlim(-.6, len(controls)-.4)
    axis.set_ylim(len(spec['roots'])-.5, -.5)
    axis.set_xticks(range(len(controls)), [f'Control {control}' for control in controls])
    axis.set_yticks(range(len(spec['roots'])), [f"{root['root_id']} / {root['head']} / {root['condition']}" for root in spec['roots']], fontsize=8)
    axis.set_title('Full-task paired targets at all 32 scheduled cuts')
    axis.legend(handles=[Patch(facecolor=palette[label], label=text) for label, text in
        ((-1, 'Continue better'), (0, 'Tie'), (1, 'Replace better'), (None, 'Missing'))],
        loc='upper center', bbox_to_anchor=(.5, -.05), ncol=2, frameon=False)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.savefig(path, dpi=160)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('freeze', type=Path)
    parser.add_argument('acceptance', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(json.loads(args.freeze.read_bytes()), json.loads(args.acceptance.read_bytes()), args.output)
    print(json.dumps(dict(status=result['status'], output=str(args.output))))
