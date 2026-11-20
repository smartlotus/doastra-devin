"""Build compact A03 development tables and a success/query-cost figure."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from research.ab_a.a03_analysis import ARMS, HEADS, analyze


def build(contract, acceptances, output):
    analysis = analyze(contract, acceptances)
    if analysis['status'] != 'COMPLETE_DESCRIPTIVE':
        raise ValueError('Finish and accept all four A03 shards before the full report')
    if any(row['status'] != 'EQUAL' for row in analysis['shadow_pairs']):
        raise ValueError('Resolve shadow contamination before the scientific report')
    total_time = sum(value['result']['active_seconds'] for value in acceptances)
    total_controls = sum(value['result']['counts']['counts']['controls'] for value in acceptances)
    if total_time > contract['active_seconds_total'] or total_controls > contract['total_controls']:
        raise ValueError('A03 aggregate scientific resource caps exceeded')
    if output.exists():
        raise FileExistsError('Preserve the prior report and use a new output directory')
    output.mkdir(parents=True)
    by_unit, run_by_unit = {}, {}
    for accepted in acceptances:
        for row in accepted['result']['episodes']:
            by_unit[row['unit_id']] = row
            run_by_unit[row['unit_id']] = accepted['compute']
    columns = ('order', 'unit_id', 'root_id', 'head', 'arm', 'status', 'full_success',
        'controls', 'physics_steps', 'policy_queries', 'shadow_queries', 'encoder_calls',
        'termination_reason', 'first_success_control', 'physical_root_sha256',
        'source_head_sha256', 'run_id', 'kernel_id', 'version')
    with (output/'A03_OUTCOMES.csv').open('x', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for unit in contract['units']:
            row, run = by_unit[unit['unit_id']], run_by_unit[unit['unit_id']]
            record = {key: row.get(key) for key in columns}
            record.update(physics_steps=50*row['controls'],
                source_head_sha256=contract['head_pins'][f"head_{row['head']}.safetensors"]['sha256'],
                run_id=run['run_id'], kernel_id=run['kernel_id'], version=run['version'])
            writer.writerow(record)
    summaries = []
    for group in analysis['head_arms']:
        rows = [row for row in by_unit.values() if row['head'] == group['head'] and row['arm'] == group['arm']]
        valid = [row for row in rows if row['status'] in ('SUCCESS', 'VALID_POLICY_FAILURE')]
        count = len(valid)
        summaries.append(dict(head=group['head'], arm=group['arm'], planned=len(rows), valid=count,
            invalid_initial=group['statuses']['INVALID_INITIAL'], successes=group['successes'],
            valid_failures=group['valid_policy_failures'],
            success_fraction_valid=group['successes']/count if count else None,
            mean_encoder_calls_valid=sum(row['encoder_calls'] for row in valid)/count if count else None,
            mean_controls_valid=sum(row['controls'] for row in valid)/count if count else None))
    with (output/'A03_ARM_SUMMARY.csv').open('x', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with (output/'A03_ANALYSIS.json').open('x', encoding='utf8') as stream:
        json.dump(analysis, stream, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
    plot(summaries, output/'A03_SUCCESS_QUERY_COST.png')
    report = ['# A03 development mechanism matrix', '',
        f"The frozen contract `{contract['contract_id']}` completed all 288 planned units across 24 development roots, two fixed FTE heads, and six execution arms.", '',
        'The question was whether repeatedly replacing a legal tail could coincide with development losses and whether the required native inputs, clocks, and shadow queries remained consistent.', '',
        '## Outcomes', '',
        '| Head | Arm | Planned | Valid | Invalid initial | Successes | Success / valid | Mean encoder calls / valid |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in summaries:
        rate = f"{row['success_fraction_valid']:.3f}" if row['success_fraction_valid'] is not None else 'NA'
        calls = f"{row['mean_encoder_calls_valid']:.1f}" if row['mean_encoder_calls_valid'] is not None else 'NA'
        report.append(f"| {row['head']} | {row['arm']} | {row['planned']} | {row['valid']} | {row['invalid_initial']} | {row['successes']} | {rate} | {calls} |")
    report += ['', 'Invalid initial states remain in the 288-unit outcome file and in the planned counts. The success fraction in this table uses only SUCCESS and VALID_POLICY_FAILURE units. No initial state was substituted.', '',
        '![Development success and encoder-call cost](A03_SUCCESS_QUERY_COST.png)', '',
        'Encoder-call cost includes both active and shadow calls. Physical time advances by the same 50 native substeps per executed control. These synchronous rollouts characterize algorithmic execution rather than deployed wall-clock control frequency.', '',
        '## Paired H6 and H1 outcomes', '',
        '| Head | Planned root pairs | H6 success / H1 failure | H6 failure / H1 success | Both success | Both failure | Invalid initial | Unresolved |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for pair in analysis['h6_h1_pairs']:
        counts = pair['counts']
        report.append(f"| {pair['head']} | {pair['planned_pairs']} | {counts['h6_rescue']} | {counts['h6_loss']} | {counts['both_success']} | {counts['both_failure']} | {counts['invalid_initial']} | {counts['unresolved']} |")
    report += ['',
        'The two heads share the same physical roots. The displayed head/root cells therefore carry shared-root dependence. These tables are descriptive development results with no significance claim.', '',
        'H6_shadow preserves the corresponding H6 active trace, outcome, query schedule, and control count. Comparisons involving an invalid initial state contain no policy continuation and remain explicitly marked in the outcome table.', '',
        '## Costs and durable evidence', '',
        '| Shard | Kaggle version | Active seconds | Controls | Drive provider ID | Archive bytes | SHA-256 |',
        '|---|---|---:|---:|---|---:|---|']
    for accepted in sorted(acceptances, key=lambda value: value['result']['shard']):
        result, run, archive = accepted['result'], accepted['compute'], accepted['archive']
        report.append(f"| {result['shard']} | {run['kernel_id']} v{run['version']} | {result['active_seconds']:.3f} | {result['counts']['counts']['controls']} | `{archive['file_id']}` | {archive['bytes']} | `{archive['sha256']}` |")
    report += ['', f'Total activity was {total_time:.3f} seconds with {total_controls:,} controls and {50*total_controls:,} native physics substeps. All four archives passed full-byte SHA-256 readback in the configured Drive destination. The host retained compact evidence and results.', '',
        '## Scientific interpretation', '',
        'The arms use their native query schedules. H6/H1 discordance can reflect plan replacement, motion scale, truncation of a chunk, and accumulated closed-loop effects. The complete chunk and selection journals support follow-up inspection of these explanations.', '',
        'The accompanying motion audit quantifies target increments and late target ranges on all known discordant cases. The coordinator records the A04 decision after reviewing those traces against PACE, RDE, and TE. The fixed paired-cut experiment measures full-horizon consequences of one initial continue/replace intervention with a common subsequent query schedule.', '',
        f"The compact numeric gate is `{analysis['gate']['disposition']}`. Its evidence and limits are recorded in A03_ANALYSIS.json. A04 admission is a separate scientific decision under the original finite plan.", '']
    (output/'A03_REPORT.md').write_text('\n'.join(report), encoding='utf8')
    return analysis


def plot(summaries, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {arm: color for arm, color in zip(ARMS, ('#264653', '#e76f51', '#2a9d8f', '#8f5ca6', '#c69214', '#607d8b'), strict=True)}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True, constrained_layout=True)
    for axis, head in zip(axes, HEADS, strict=True):
        for index, row in enumerate(value for value in summaries if value['head'] == head):
            if row['success_fraction_valid'] is None:
                continue
            x, y = row['mean_encoder_calls_valid'], row['success_fraction_valid']
            axis.scatter(x, y, color=colors[row['arm']], s=52, marker='s' if row['arm'] == 'H6_shadow' else 'o')
            axis.annotate(row['arm'], (x, y), xytext=(5, 8+(index%2)*9),
                          textcoords='offset points', fontsize=8, color=colors[row['arm']])
        axis.set_title(f'Frozen FTE head {head}')
        axis.set_xlabel('Mean encoder calls per valid episode')
        axis.set_ylim(-.05, 1.08)
        axis.margins(x=.13)
        axis.grid(alpha=.2)
    axes[0].set_ylabel('Full success fraction among valid episodes')
    figure.savefig(path, dpi=180)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('contract', type=Path)
    parser.add_argument('--acceptance', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(json.loads(args.contract.read_bytes()),
        [json.loads(path.read_bytes()) for path in args.acceptance], args.output)
    print(json.dumps(dict(status=result['status'], planned=result['matrix']['planned'], output=str(args.output))))
