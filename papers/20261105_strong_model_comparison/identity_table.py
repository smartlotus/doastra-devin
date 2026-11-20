"""Generate the model-identity table from recorded checkpoint facts."""
from pathlib import Path


def build_identity(read, smol_latest, tex, tables, act_contract, pi0_index):
    ac = read(act_contract)
    sizes = sorted(v['checkpoint_bytes'] for v in ac['model_bindings'].values())
    pi0 = read(pi0_index)
    pi0_final = next(c for c in pi0['checkpoints'] if c['step'] == 5000)
    smol_bytes = read(smol_latest)['bytes']
    lines = [
        r'\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}',
        r'\caption{Model-side identity and exposure recorded by each stratum. Byte counts are full training-state '
        r'checkpoints, not inference-active parameter counts; the retained rows are not re-measured here. The four '
        f'ACT full states are {sizes[0]:,} to {sizes[-1]:,} bytes.}}'
        r'\label{tab:identity}',
        r'\begin{tabular}{>{\raggedright\arraybackslash}p{.18\linewidth}>{\raggedright\arraybackslash}p{.36\linewidth}rr}\toprule',
        r'Family & Recorded endpoint & Full-state bytes & Evaluation units\\ \midrule',
        r'Retained comparison & fixed September 2026 recipes (3,000-update heads; 5,000-update ACT) & '
        r'not re-measured & 15 instances $\times$ 100 home states \\',
        'ACT 384-contract & 4 checkpoints, training-episode dose 24/96, step 5000 & '
        f'{sizes[0] / 1e6:.1f} MB each & 48 roots $\\times$ 2 conditions \\\\',
        f'SmolVLA pair & base \\texttt{{c83c3163}} $+$ 250 updates & {smol_bytes:,} & 12 fixed initial states \\\\',
        f'$\\pi_0$ & 5,000 optimizer updates, final step5000.pt & {pi0_final["bytes"]:,} & 12 final episodes \\\\',
        r'\bottomrule\end{tabular}\end{table}', '',
    ]
    tex(Path(tables) / 'identity.tex', '\n'.join(lines))
    return dict(act_bytes=sizes, smol_bytes=smol_bytes, pi0_bytes=pi0_final['bytes'])
