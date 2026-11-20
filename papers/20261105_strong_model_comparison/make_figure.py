"""Render the four-panel success figure from derived.json (no model calls)."""
import json
import math
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / 'derived.json').read_text(encoding='utf8'))
OUT = HERE / 'images'
OUT.mkdir(exist_ok=True)

plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'axes.linewidth': 0.6})


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def panel(ax, title, rows, color, interval=True):
    labels = [r[0] for r in rows][::-1]
    pct = [100 * r[1] / r[2] for r in rows][::-1]
    y = range(len(rows))
    ax.barh(list(y), pct, color=color, alpha=.85, height=.6, edgecolor='black', linewidth=.4)
    hi = list(pct)
    if interval:
        lo = [100 * wilson(r[1], r[2])[0] for r in rows][::-1]
        hi = [100 * wilson(r[1], r[2])[1] for r in rows][::-1]
        ax.errorbar(pct, list(y), xerr=[[max(0.0, p - l) for p, l in zip(pct, lo)],
                                      [max(0.0, h - p) for p, h in zip(pct, hi)]],
                    fmt='none', ecolor='black', elinewidth=.7, capsize=2)
    for yi, (p, r) in enumerate(zip(pct, rows[::-1])):
        ax.text(min(98, max(p, hi[yi]) + 2), yi, f'{r[1]}/{r[2]}', va='center', fontsize=6.5)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_title(title, fontsize=8, pad=4)
    ax.grid(axis='x', color='0.9', linewidth=.5)
    ax.set_axisbelow(True)


fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0))
old = D['old']
panel(axes[0, 0], 'A  Retained 100-state pool (complete)', [
    ('DDIM25', old['ddim25']['k'], old['ddim25']['n']),
    ('DDPM100 teacher', old['teacher']['k'], old['teacher']['n']),
    ('FTE 6101', old['fte_6101']['k'], old['fte_6101']['n']),
    ('FTE 6102', old['fte_6102']['k'], old['fte_6102']['n']),
    ('Native ACT 7101', old['act_7101']['k'], old['act_7101']['n']),
    ('Native ACT 7102', old['act_7102']['k'], old['act_7102']['n']),
], '#7f7f7f')
panel(axes[0, 1], 'B  ACT: 384 registered, 382 observed (final)' if D['act'].get('final') else 'B  ACT 384-unit contract (accepted prefix)', [
    ('home', D['act']['home_k'], D['act']['home_n']),
    ('target X+30 mm', D['act']['shift_k'], D['act']['shift_n']),
    ('observed outcomes', D['act']['k'], D['act']['n']),
], '#1f77b4', interval=False)
panel(axes[1, 0], 'C  SmolVLA paired pilot (12 states)', [
    ('base', D['smol']['base_k'], D['smol']['base_n']),
    ('250-update', D['smol']['cand_k'], D['smol']['cand_n']),
], '#2ca02c')
panel(axes[1, 1], 'D  $\\pi_0$ final evaluation', [
    ('home', 0, D['pi0']['home_n']),
    ('target X+30 mm', 0, D['pi0']['shift_n']),
    ('all', 0, D['pi0']['n']),
], '#d62728')

for ax in axes[:, 0]:
    ax.set_xlabel('Task success (percent)', fontsize=7)
for ax in axes[:, 1]:
    ax.set_xlabel('Task success (percent)', fontsize=7)
fig.tight_layout(h_pad=1.2)
figure = OUT / 'success_by_stratum.png'
buffer = BytesIO()
fig.savefig(buffer, format='png', dpi=300)
content = buffer.getvalue()
if not figure.is_file() or figure.read_bytes() != content:
    pending = figure.with_suffix('.tmp')
    pending.write_bytes(content)
    pending.replace(figure)
print('verified', figure)
