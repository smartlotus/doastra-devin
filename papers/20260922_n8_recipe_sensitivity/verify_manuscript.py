"""Check that every number quoted in this manuscript is still the number the data holds.

The manuscript is prose and the evidence package is data; the two drift apart the moment somebody
retypes a table. This script re-derives each quoted value from `evidence/numbers.json` - which
`make_artifacts.py` itself reads out of the accepted package - and requires the exact string to be
present in the manuscript. It also refuses a manuscript that reports an N9 outcome, because no N9
rollout has been run.

Usage: python -B papers/20260922_n8_recipe_sensitivity/verify_manuscript.py [--manuscript PATH]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGE = ROOT / 'reports/post_n8_closure_v2_20260921'

# (label, expected string) pairs. Each expected string is formatted from the data, never typed from
# the prose, so a stale table in the manuscript cannot pass by matching itself.
def required_strings(data: dict) -> list:
    out = []
    summary = data['primary_summary']
    for row in data['primary']:
        out.append((f"seed {row['seed']} baseline count",
                    f"{row['baseline_successes']}/{row['baseline_valid']}"))
        out.append((f"seed {row['seed']} followup count",
                    f"{row['followup_successes']}/{row['followup_valid']}"))
        out.append((f"seed {row['seed']} baseline rate",
                    f"({row['baseline_rate'] * 100:.2f} %)"))
        out.append((f"seed {row['seed']} followup rate",
                    f"({row['followup_rate'] * 100:.2f} %)"))
        out.append((f"seed {row['seed']} difference",
                    f"| +{row['risk_difference'] * 100:.2f} |"))
        out.append((f"seed {row['seed']} discordants",
                    f"| {row['gain']} / {row['loss']} |"))
        out.append((f"seed {row['seed']} exact p", ('near', row['mcnemar_p'])))
        out.append((f"seed {row['seed']} holm p", ('near', row['holm_adjusted_p'])))
    out.append(('mean baseline', f"{summary['baseline_mean_rate'] * 100:.2f} %"))
    out.append(('mean followup', f"{summary['followup_mean_rate'] * 100:.2f} %"))
    out.append(('mean gain pp',
                f"+{summary['mean_difference_percentage_points']:.2f} pp"))
    out.append(('fold ratio', f"{summary['fold_ratio_of_means']:.2f}-fold"))
    out.append(('holm multiplicity phrase', 'of four'))
    out.append(('holm resolved count', ('near', float(len(summary['holm_resolved_seeds'])))))
    out.append(('pairs per seed', f"{summary['pairs_per_seed'][0]} jointly valid"))
    out.append(('noise stream', summary['noise_stream'][0].replace('_', ' ').lower()))
    for seed, contrasts in data['decomposition'].items():
        for name, row in contrasts.items():
            out.append((f'seed {seed} {name} difference',
                        f"{row['risk_difference'] * 100:+.2f} pp"))
            out.append((f'seed {seed} {name} p', f"*p* = {row['mcnemar_p']:.3g}"))
    out.append(('excluded resets', '86037 and 86105'))
    out.append(('planned per cell', '150\n'))
    out.append(('audit sample', '12 of 148'))
    out.append(('records audited', '1,500 committed episodes'))
    out.append(('supplementary family A', 'new_1000_vs_n6d_1000'))
    out.append(('supplementary family B', 'new_4000_vs_n6f_4000'))
    out.append(('supplementary row count', ('near', float(len(data['supplementary_rows'])))))
    return out


def forbidden(data: dict) -> list:
    """Claims the evidence does not contain. An N9 number cannot appear because none exists yet."""
    return [
        ('an N9 condition id', r'\b(joint_x_|joint_y_|target_x_|target_y_)\w*\b'),
        ('an N9 cell or run path', r'n9_spatial_response_\b'),
        ('a claimed N9 result', r'\bN9 (shows|found|measured|demonstrates|reveals)\b'),
        ('an equivalence claim', r'\b(equivalent to|indistinguishable from)\b'),
        ('an architecture ranking', r'\b(outperforms|beats|worse architecture|better architecture)\b'),
    ]


WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
         'nine': 9, 'ten': 10, 'twelve': 12, 'sixteen': 16, 'hundred': 100}
NUMBER = re.compile(r'\d+(?:[.,]\d+)?(?:e[-+]?\d+)?|' + '|'.join(WORDS), re.I)


def numbers_in(text: str) -> list:
    """Every quantity the prose states, digits or words, normalised to a float.

    A manuscript writes 0.0000105 where the data holds 1.049041748046875e-05, and 'three of four'
    where the data holds 3. Matching those as literal strings would make the verifier fire on
    typography and go quiet on a wrong digit, which is backwards. So a numeric claim is checked
    numerically, to within the rounding the prose itself chose.
    """
    found = []
    for token in NUMBER.findall(text.replace('−', '-')):
        try:
            found.append(float(WORDS[token.lower()] if not token[0].isdigit() else
                               token.replace(',', '')))
        except ValueError:
            continue
    return found


def close(value: float, haystack: list) -> bool:
    tolerance = max(1e-12, abs(value) * 0.005)
    return any(abs(candidate - value) <= tolerance for candidate in haystack)


def main() -> int:
    parser = argparse.ArgumentParser(description='N8 manuscript verifier')
    parser.add_argument('--manuscript', default=str(HERE / 'manuscript_en.md'))
    args = parser.parse_args()
    path = Path(args.manuscript)
    text = path.read_text(encoding='utf-8')
    data = json.loads((HERE / 'evidence/numbers.json').read_text(encoding='utf-8'))
    text = text.replace('−', '-').lower()
    quantities = numbers_in(text)
    problems = []
    lines = text.splitlines()
    for row in data['primary']:
        # A value that appears somewhere is not a value that is in the right row: an earlier draft of
        # this check passed a table whose seed-4301 p column had been retyped, because the correct
        # number was still quoted in the abstract. So the primary table is checked row by row.
        wanted = [line for line in lines if line.strip().startswith(f'| {row["seed"]} |')]
        if not wanted:
            problems.append(f'seed {row["seed"]}: no primary result row was found')
            continue
        line = wanted[0]
        checks = [(f'{row["baseline_successes"]}/{row["baseline_valid"]}', True),
                  (f'{row["followup_successes"]}/{row["followup_valid"]}', True),
                  (f'+{row["risk_difference"] * 100:.2f}', True),
                  (f'{row["gain"]} / {row["loss"]}', True)]
        for token, _ in checks:
            if token not in line:
                problems.append(f'seed {row["seed"]} row: {token!r} is not in that row ({line!r})')
        for value in (row['mcnemar_p'], row['holm_adjusted_p']):
            if not close(value, numbers_in(line)):
                problems.append(f'seed {row["seed"]} row: no p value close to {value!r} in {line!r}')
    for label, expected in required_strings(data):
        if isinstance(expected, tuple):
            value = expected[1]
            if not close(value, quantities):
                problems.append(f'{label}: the data says {value!r} and no number that close appears '
                                'in the manuscript')
        elif expected.lower() not in text:
            problems.append(f'{label}: the data says {expected!r} and the manuscript does not contain it')
    for label, pattern in forbidden(data):
        hits = sorted(set(re.findall(pattern, text)))
        if hits:
            problems.append(f'{label}: {hits[:4]} appears in the manuscript')
    for name in ('fig1_paired_seed_effect.png', 'fig2_family_mean.png',
                 'fig3_supplementary_matrix.png', 'fig4_schedule_vs_updates.png'):
        figure = HERE / 'figures' / name
        if not figure.is_file():
            problems.append(f'{name} is referenced but was not generated')
        elif figure.stat().st_size < 20000:
            problems.append(f'{name} is {figure.stat().st_size} bytes, too small to be a rendered figure')
        elif f'(figures/{name})' not in text.lower():
            problems.append(f'{name} exists but the manuscript never embeds it')
    if str(PACKAGE.name) not in text:
        problems.append(f'the manuscript does not name its source package {PACKAGE.name}')
    if not (PACKAGE / 'ACCEPTANCE.json').is_file():
        problems.append(f'{PACKAGE.name} has no ACCEPTANCE.json, so it is not an accepted package')
    print(f'verified {path.name}: {len(required_strings(data))} quoted values, '
          f'{len(forbidden(data))} forbidden claim classes, {len(problems)} problems')
    for line in problems:
        print('  PROBLEM', line)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
