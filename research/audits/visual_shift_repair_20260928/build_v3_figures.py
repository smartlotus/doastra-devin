"""Build the V3 evidence figures from the analysis tables only (L1-PUSHT-V3-CLOSE step 6).

Deterministic and offline: reads `final_analysis/*.csv`, writes PNGs plus the exact plotted tables
under `figure_data/`, and never redraws a number that is not in a table. Rates are plotted in percent;
gains are plotted in percentage points and labelled as such, because conflating the two is the single
easiest way to overstate a small effect.

No figure here uses an image generator, and no figure adds data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CONDITION_ORDER = ['joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020']
DIRECTION_LABEL = {'joint_x_m020': 'x \u2212 20 mm', 'joint_x_p020': 'x + 20 mm',
                   'joint_y_m020': 'y \u2212 20 mm', 'joint_y_p020': 'y + 20 mm'}
CONTROL = '#4f6d7a'
TREATMENT = '#c1553d'
GATE = '#8a6d3b'
SEED_PAIRS = ('4407', '4408', '4409')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(analysis_dir):
    table = read_csv(analysis_dir / 'FULL_CONDITION_TABLE.csv')
    effects = read_csv(analysis_dir / 'PAIRED_EFFECTS.csv')
    decision = json.loads((analysis_dir / 'DECISION.json').read_text(encoding='utf-8-sig'))
    cost = json.loads((analysis_dir / 'COST_LEDGER.json').read_text(encoding='utf-8-sig'))
    return table, effects, decision, cost


def figure_rates(table, out, gate_pp):
    """Home and mean-shifted absolute rates for C and T, shown per seed pair, never averaged away."""
    def value(seed, endpoint, arm):
        conditions = ['home'] if endpoint == 'home' else CONDITION_ORDER
        rows = [r for r in table if r['optimizer_seed'] == seed and r['arm'] == arm
                and r['condition'] in conditions]
        eligible = sum(int(r['eligible']) for r in rows)
        hits = sum(int(r['successes']) for r in rows)
        return 100.0 * hits / eligible if eligible else 0.0

    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=150)
    width = 0.2
    positions = np.arange(len(SEED_PAIRS))
    # colour must encode exactly what the legend claims: four visually distinct series, because the
    # first draft reused one colour per arm and the reader could only tell the bars apart by position
    series = [('C home', '#2f4b5e', [value(s, 'home', 'C') for s in SEED_PAIRS], -1.5 * width),
              ('T home', '#c1553d', [value(s, 'home', 'T') for s in SEED_PAIRS], -0.5 * width),
              ('C shifted (mean of 4)', '#8aa9b8',
               [value(s, 'shifted', 'C') for s in SEED_PAIRS], 0.5 * width),
              ('T shifted (mean of 4)', '#e3a08c',
               [value(s, 'shifted', 'T') for s in SEED_PAIRS], 1.5 * width)]
    for label, colour, values, offset in series:
        bars = ax.bar(positions + offset, values, width, color=colour, label=label)
        for bar, value_ in zip(bars, values):
            ax.annotate(f'{value_:.1f}', (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha='center', va='bottom', fontsize=8)
    ax.set_xticks(positions)
    ax.set_xticklabels([f'seed pair {s}' for s in SEED_PAIRS])
    ax.set_ylabel('eligible-reset success rate (percent)')
    ax.set_title('V3 absolute success rates by seed pair: home and mean shifted endpoint\n'
                 '(percent of eligible resets; the gains in figure 2 are percentage points)')
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=8, ncol=2, loc='upper right')
    ax.set_ylim(0, max(50, max(v for _, _, vs, _ in series for v in vs) + 12))
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return [{'seed_pair': s, 'C_home_percent': round(value(s, 'home', 'C'), 4),
             'T_home_percent': round(value(s, 'home', 'T'), 4),
             'C_shifted_percent': round(value(s, 'shifted', 'C'), 4),
             'T_shifted_percent': round(value(s, 'shifted', 'T'), 4)} for s in SEED_PAIRS]


def figure_directions(table, out, gate_pp):
    """Every shift direction separately: the spread is the point, not an average of it."""
    def gain(seed, condition):
        rows = {r['arm']: r for r in table if r['optimizer_seed'] == seed
                and r['condition'] == condition}
        if 'C' not in rows or 'T' not in rows:
            return None
        c = rows['C']; t = rows['T']
        return 100.0 * (int(t['successes']) / int(t['eligible'])
                        - int(c['successes']) / int(c['eligible']))

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=150)
    width = 0.2
    positions = np.arange(len(CONDITION_ORDER))
    for index, seed in enumerate(SEED_PAIRS):
        values = [gain(seed, condition) for condition in CONDITION_ORDER]
        bars = ax.bar(positions + (index - 1) * width, values, width,
                      color=(CONTROL, '#7a9aa8', TREATMENT)[index % 3],
                      label=f'seed pair {seed}')
        for bar, value_ in zip(bars, values):
            ax.annotate(f'{value_:+.1f}', (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha='center', va='bottom' if value_ >= 0 else 'top', fontsize=7)
    macro = [np.mean([gain(seed, condition) for seed in SEED_PAIRS]) for condition in CONDITION_ORDER]
    ax.axhline(gate_pp, color=GATE, linestyle='--', linewidth=1.4,
               label=f'frozen investment gate +{gate_pp:g} pp (mean over directions)')
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels([DIRECTION_LABEL[c] for c in CONDITION_ORDER])
    ax.set_ylabel('T minus C success rate (percentage points)')
    ax.set_title('V3 shifted-endpoint effect per joint-shift direction and seed pair\n'
                 '(per-direction values are descriptive; the registered endpoint is the mean over '
                 'directions)')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return [{'condition': condition, 'label': DIRECTION_LABEL[condition],
             **{f'gain_pp_{seed}': round(gain(seed, condition), 4) for seed in SEED_PAIRS},
             'macro_mean_pp': round(float(macro[i]), 4)}
            for i, condition in enumerate(CONDITION_ORDER)]


def figure_cost(cost, out):
    """Receipt-subtotal cost against the frozen cap, with prefixes shown as inside-the-job."""
    training = cost['components']['training']['hours']
    evaluation = cost['components']['evaluation']['hours']
    cap = cost['cap_hours']
    fig, ax = plt.subplots(figsize=(9.2, 2.9), dpi=150)
    ax.barh([0], [training], color=CONTROL, label=f'training {training:.2f} h (6 jobs)')
    ax.barh([0], [evaluation], left=[training], color=TREATMENT,
            label=f'evaluation {evaluation:.2f} h (30 cells)')
    ax.axvline(cap, color=GATE, linestyle='--', linewidth=1.5, label=f'frozen cap {cap:g} h')
    ax.set_yticks([])
    ax.set_xlabel('active GPU hours from receipts (a subtotal, not wall-clock)')
    ax.set_title(f'V3 measured cost: {cost["total_hours"]:.2f} h of the {cap:g} h cap')
    ax.legend(fontsize=8, loc='lower right')
    ax.set_xlim(0, cap * 1.02)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {'training_hours': round(training, 6), 'evaluation_hours': round(evaluation, 6),
            'total_hours': cost['total_hours'], 'cap_hours': cap,
            'prefix_jobs_counted_inside_training': cost['prefix_accounting'],
            'pause_records_not_retries': len(cost['retry_attempt_records'])}


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval='')
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', default=str(
        ROOT / 'reports/l1_visual_shift/identity_80de56e3de9b/final_analysis'))
    args = parser.parse_args(argv)
    analysis = Path(args.analysis).resolve()
    figures = analysis / 'figures'
    data = analysis / 'figure_data'
    figures.mkdir(parents=True, exist_ok=True)
    table, effects, decision, cost = load(analysis)
    gate_pp = float(decision['frozen_thresholds']['mean_dG_min']) * 100.0

    rates = figure_rates(table, figures / 'fig1_rates_by_seed_and_endpoint.png', gate_pp)
    directions = figure_directions(table, figures /
                                   'fig2_shift_direction_effects.png', gate_pp)
    cost_summary = figure_cost(cost, figures / 'fig3_cost_ledger.png')
    write_csv(data / 'fig1_rates.csv', rates)
    write_csv(data / 'fig2_directions.csv', directions)
    write_csv(data / 'fig3_cost.csv', [cost_summary])
    hashes = {path.name: sha256(path) for path in sorted(figures.glob('*.png'))}
    (analysis / 'FIGURE_HASHES.json').write_text(json.dumps({
        'schema': 'l1-v3-figure-hashes-v1',
        'generated_from': 'FULL_CONDITION_TABLE.csv, COST_LEDGER.json, DECISION.json only',
        'renderer': 'matplotlib Agg, fixed colours, no image generation',
        'figures': hashes}, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'figures': hashes, 'macro_mean_dG_pp': round(
        decision['macro']['mean_dG'] * 100, 4), 'gate_pp': gate_pp,
        'per_direction_macro': {row['label']: row['macro_mean_pp'] for row in directions}},
        indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
