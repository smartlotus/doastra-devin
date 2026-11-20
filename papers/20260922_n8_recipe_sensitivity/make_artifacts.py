"""Derive every figure and every quoted number in this manuscript from the accepted N8 package.

Source of truth: `reports/post_n8_closure_v2_20260921`. Nothing here is typed in from a summary, and
nothing here is a projection of the N9 design, which has not been run. Running this script rewrites
`figures/` and `evidence/numbers.json`; `verify_manuscript.py` then re-derives the figures quoted in
`manuscript_en.md` from that JSON and fails if the prose and the data disagree.

Usage: python -B papers/20260922_n8_recipe_sensitivity/make_artifacts.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGE = ROOT / 'reports/post_n8_closure_v2_20260921'
FIGURES = HERE / 'figures'
EVIDENCE = HERE / 'evidence'
STYLE = matplotlib.rcParams.copy()
matplotlib.rcParams.update({
    'figure.dpi': 150, 'savefig.dpi': 200, 'font.size': 9, 'axes.titlesize': 10,
    'axes.labelsize': 9, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'axes.grid': True, 'grid.alpha': .25, 'grid.linewidth': .6})
BLUE, ORANGE, GREY, RED, GREEN = '#3f6fb4', '#e08b2a', '#7a7a7a', '#b03a3a', '#2f7d4f'


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def primary_rows() -> list:
    """The four planned optimizer seeds, from the paired audit that produced the accepted table."""
    audit = read(PACKAGE / 'pf2/new4_within_seed_recipe/paired_validity_audit.json')
    rows = []
    for cell in audit['cells']:
        base, follow = cell['marginals']['baseline'], cell['marginals']['followup']
        contrast = cell['contrast']
        rows.append({
            'seed': cell['baseline']['seed'],
            'baseline_cell': f"{cell['baseline']['run']}/{cell['baseline']['node']}",
            'followup_cell': f"{cell['followup']['run']}/{cell['followup']['node']}",
            'baseline_successes': base['successes'], 'baseline_valid': base['valid'],
            'baseline_rate': base['rate'], 'baseline_wilson': [base['wilson_lo'], base['wilson_hi']],
            'followup_successes': follow['successes'], 'followup_valid': follow['valid'],
            'followup_rate': follow['rate'], 'followup_wilson': [follow['wilson_lo'],
                                                                 follow['wilson_hi']],
            'pairs': cell['pairs']['pairs_used'],
            'gain': cell['pairs']['discordant_followup_only'],
            'loss': cell['pairs']['discordant_baseline_only'],
            'risk_difference': contrast['estimate'],
            'wald_interval': contrast['wald_interval'],
            'mcnemar_p': contrast['mcnemar_exact_two_sided_p'],
            'holm_adjusted_p': contrast['holm_adjusted_p'],
            'holm_family_size': contrast['holm_family_size'],
            'noise_stream': cell['inference_stream']['status']})
    return sorted(rows, key=lambda row: row['seed'])


def decomposition_rows() -> dict:
    """D -> S -> F at the two original seeds: schedule alone, updates alone, and both."""
    out = {}
    for contrast in ('schedule_S_minus_D', 'duration_F_minus_S', 'combined_reference'):
        audit = read(PACKAGE / f'pf2/{contrast}/paired_validity_audit.json')
        for cell in audit['cells']:
            row = {'baseline': cell['marginals']['baseline'], 'followup': cell['marginals']['followup'],
                   'risk_difference': cell['contrast']['estimate'],
                   'mcnemar_p': cell['contrast']['mcnemar_exact_two_sided_p'],
                   'holm_adjusted_p': cell['contrast']['holm_adjusted_p'],
                   'holm_family_size': cell['contrast']['holm_family_size'],
                   'pairs': cell['pairs']['pairs_used'],
                   'gain': cell['pairs']['discordant_followup_only'],
                   'loss': cell['pairs']['discordant_baseline_only']}
            out.setdefault(cell['baseline']['seed'], {})[contrast] = row
    return out


def supplementary_rows() -> list:
    with open(PACKAGE / 'pf4/N8B_MATCHED_COMPARISONS.csv', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def completeness_rows() -> list:
    with open(PACKAGE / 'CELL_COMPLETENESS.csv', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def fig1_primary(rows) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    for index, row in enumerate(rows):
        y = len(rows) - index - 1
        ax.plot([row['baseline_rate'] * 100, row['followup_rate'] * 100], [y, y],
                color=GREY, lw=1.6, zorder=1)
        ax.errorbar(row['baseline_rate'] * 100, y, xerr=[[100 * (row['baseline_rate'] -
                                                               row['baseline_wilson'][0])],
                                                         [100 * (row['baseline_wilson'][1] -
                                                                row['baseline_rate'])]],
                    fmt='o', color=BLUE, ms=6, capsize=3, lw=1.2, zorder=2)
        ax.errorbar(row['followup_rate'] * 100, y, xerr=[[100 * (row['followup_rate'] -
                                                               row['followup_wilson'][0])],
                                                         [100 * (row['followup_wilson'][1] -
                                                                row['followup_rate'])]],
                    fmt='o', color=ORANGE, ms=6, capsize=3, lw=1.2, zorder=2)
        verdict = 'Holm-significant' if row['holm_adjusted_p'] < 0.05 else 'not resolved'
        ax.annotate(f"{verdict}  Holm p={row['holm_adjusted_p']:.3g}  "
                    f"{row['gain']}/{row['loss']} pairs",
                    xy=(28.5, y), va='center', ha='left', fontsize=7.0,
                    color=GREEN if row['holm_adjusted_p'] < 0.05 else GREY)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"seed {row['seed']}\n{row['pairs']} pairs" for row in reversed(rows)],
                       fontsize=7.6)
    ax.set_xlabel('Closed-loop home success (% of valid resets; bars are Wilson 95%)')
    ax.set_xlim(0, 46)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.axvspan(27.5, 46, color='#f4f4f4', zorder=0)
    ax.set_title('Home success, 1000 vs 4000 updates: four new seeds', fontsize=10)
    ax.axvline(0, color=STYLE['axes.edgecolor'], lw=.8)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig1_paired_seed_effect.png')
    plt.close(fig)


def fig2_family(rows) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    base = [row['baseline_rate'] * 100 for row in rows]
    follow = [row['followup_rate'] * 100 for row in rows]
    ax.scatter([1] * len(base), base, color=BLUE, s=42, label='1000 updates', zorder=3)
    ax.scatter([2] * len(follow), follow, color=ORANGE, s=42, label='4000 updates', zorder=3)
    ax.plot([1, 2], [sum(base) / len(base), sum(follow) / len(follow)], color=RED, lw=1.6,
            ls='--', label='descriptive mean of the four models')
    for index in range(len(rows)):
        ax.plot([1, 2], [base[index], follow[index]], color=GREY, lw=.8, alpha=.7, zorder=2)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f'1000 updates\nmean {sum(base) / len(base):.2f}%',
                        f'4000 updates\nmean {sum(follow) / len(follow):.2f}%'])
    ax.set_ylabel('Success (% of valid resets)')
    ax.set_ylim(0, 22)
    ax.legend(loc='upper left', fontsize=7.4)
    ax.set_title('Recipe-sensitive home success on one fixed demonstration pool\n'
                 '(four trained models, not four independent samples)', fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig2_family_mean.png')
    plt.close(fig)


def fig3_supplementary(rows) -> None:
    families = {}
    for row in rows:
        families.setdefault(row['family'], []).append(row)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    position = 0
    ticks, labels = [], []
    for family in sorted(families):
        members = sorted(families[family], key=lambda row: float(row['risk_difference_'
                                                                   'replicate_minus_committed']))
        ax.annotate(family, xy=(0.02, position + len(members) + .4), fontsize=8,
                    color=GREY, ha='left')
        for row in members:
            value = float(row['risk_difference_replicate_minus_committed']) * 100
            low, high = json.loads(row['wald_interval'].replace("'", '"'))
            low, high = low * 100, high * 100
            holm = float(row['holm_adjusted_p'])
            colour = GREEN if holm < 0.05 else GREY
            ax.plot([low, high], [position, position], color=colour, lw=1.5)
            ax.plot([value], [position], 'o', color=colour, ms=4.5)
            ticks.append(position)
            labels.append(f"{row['replicate_cell'].split('/')[-1]} vs "
                          f"{row['committed_cell'].split('/')[-1]}")
            position += 1
        position += 1
    ax.axvline(0, color=RED, lw=1, ls=':')
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.set_ylim(-1, position)
    ax.set_xlabel('Paired risk difference, replicate minus committed cell (percentage points)',
                  fontsize=8.4)
    ax.set_title('Frozen supplementary matrix: 16 comparisons in two families of eight',
                 fontsize=9.5)
    left, right = ax.get_xlim()
    ax.set_xlim(min(left, -9.0), max(right, 22.0))
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig3_supplementary_matrix.png')
    plt.close(fig)


def fig4_decomposition(table) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    names = [('schedule_S_minus_D', 'schedule only\n(D to S)'),
             ('duration_F_minus_S', 'updates only\n(S to F)'),
             ('combined_reference', 'both\n(D to F)')]
    seeds = sorted(table)
    width = 0.26
    for bar_index, (name, _) in enumerate(names):
        for seed_index, seed in enumerate(seeds):
            row = table[seed][name]
            value = row['risk_difference'] * 100
            x = bar_index + (seed_index - 0.5) * width
            ax.bar(x, value, width=width, color=BLUE if seed_index == 0 else ORANGE,
                   edgecolor='white', linewidth=.5,
                   label=f'seed {seed}' if bar_index == 0 else None)
            ax.annotate(f'{value:+.2f}\np={row["mcnemar_p"]:.2g}', xy=(x, value), ha='center',
                        va='bottom' if value >= 0 else 'top', fontsize=6.2, color=GREY,
                        xytext=(0, 3 if value >= 0 else -3), textcoords='offset points')
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([label for _, label in names], fontsize=7.6)
    ax.set_xlim(-0.55, len(names) - 0.45)
    ax.set_ylim(-5.0, 13.5)
    ax.axhline(0, color=STYLE['axes.edgecolor'], lw=.8)
    ax.set_ylabel('Paired risk difference (percentage points)')
    ax.legend(fontsize=7.4, loc='upper left', ncol=2)
    ax.set_title('Two original seeds: schedule and extra updates do not order the same way',
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(FIGURES / 'fig4_schedule_vs_updates.png')
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    rows = primary_rows()
    table = decomposition_rows()
    supplementary = supplementary_rows()
    completeness = completeness_rows()
    base_mean = sum(row['baseline_rate'] for row in rows) / len(rows)
    follow_mean = sum(row['followup_rate'] for row in rows) / len(rows)
    resolved = [row for row in rows if row['holm_adjusted_p'] < 0.05]
    payload = {
        'source_package': PACKAGE.name,
        'provenance': 'every value below is read from the accepted package by this script; none is '
                      'transcribed',
        'primary': rows,
        'primary_summary': {
            'seeds': [row['seed'] for row in rows],
            'baseline_mean_rate': base_mean, 'followup_mean_rate': follow_mean,
            'mean_difference_percentage_points': (follow_mean - base_mean) * 100,
            'fold_ratio_of_means': follow_mean / base_mean,
            'holm_resolved_seeds': [row['seed'] for row in resolved],
            'holm_unresolved_seeds': [row['seed'] for row in rows if row not in resolved],
            'pairs_per_seed': sorted({row['pairs'] for row in rows}),
            'noise_stream': sorted({row['noise_stream'] for row in rows})},
        'decomposition': {str(seed): table[seed] for seed in sorted(table)},
        'supplementary_families': sorted({row['family'] for row in supplementary}),
        'supplementary_rows': supplementary,
        'excluded_reset_seeds': sorted({row['excluded_reset_seeds'] for row in completeness
                                        if row['kind'] == 'eval'}),
        'nodes_reconciled': len(completeness),
        'what_is_not_here': [
            'any N9 result: the spatial response study is designed and its runner is implemented, '
            'but no policy rollout of it has been run',
            'any model-population interval: four optimizer seeds are four trained models',
            'any equivalence claim in the frozen supplementary matrix: no difference was detected, '
            'which is not the same as none existing']}
    (EVIDENCE / 'numbers.json').write_text(json.dumps(payload, indent=1), encoding='utf-8')
    fig1_primary(rows)
    fig2_family(rows)
    fig3_supplementary(supplementary)
    fig4_decomposition(table)
    print(json.dumps({'figures': sorted(p.name for p in FIGURES.glob('fig*.png')),
                      'primary_mean_baseline': round(base_mean * 100, 2),
                      'primary_mean_followup': round(follow_mean * 100, 2),
                      'holm_resolved': [row['seed'] for row in resolved],
                      'excluded_reset_seeds': payload['excluded_reset_seeds']}, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
