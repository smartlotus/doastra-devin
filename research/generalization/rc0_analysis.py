"""L1_RC0_FRAME_PILOT_V1 analysis — the frozen M04 estimator (written before any result).

Reads the per-cell `gate.json` records produced by the eval driver, checks completeness
and eligibility, computes the registered estimands (plan §6.5) and applies the frozen
investment gate exactly once.  Empty or missing inputs raise; nothing here imputes,
refills or re-pools.  CPU-offline.
"""
from __future__ import annotations

import json
from pathlib import Path

SHIFTED = ('joint_x_m020', 'joint_x_p020', 'joint_y_m020', 'joint_y_p020')


def _read_gate(cell_dir, expected_count=None):
    path = Path(cell_dir) / 'gate.json'
    if not path.exists():
        raise ValueError(f'missing gate record: {cell_dir}')
    gate = json.loads(path.read_text(encoding='utf-8-sig'))
    for key in ('arm', 'optimizer_seed', 'condition', 'valid', 'successes',
                'protocol_digest', 'jobs_hash'):
        if key not in gate:
            raise ValueError(f'gate record lacks {key}: {cell_dir}')
    if int(gate['valid']) <= 0:
        raise ValueError(f'gate declares no valid resets: {cell_dir}')
    if 'count' in gate:
        count = int(gate['count'])
    elif 'invalid_count' in gate:
        count = int(gate['valid']) + int(gate['invalid_count'])
    else:
        count = expected_count
    if count is None:
        raise ValueError(f'gate record has no count and none is registered: {cell_dir}')
    if expected_count is not None and count != int(expected_count):
        raise ValueError(f'gate count {count} != registered {expected_count}: {cell_dir}')
    gate['count'] = count
    if 'invalid_count' in gate and int(gate['valid']) + int(gate['invalid_count']) != count:
        raise ValueError(f'valid + invalid_count != count at {cell_dir}')
    return gate


def collect_cells(run_root, cells, digest12):
    """Assemble one row per registered cell; refuse missing, extra or drifted cells."""
    base = Path(run_root) if run_root is not None \
        else Path(__file__).resolve().parents[2]
    rows = {}
    for cell in cells:
        gate = _read_gate(base / cell['run'], expected_count=cell['count'])
        if not gate['protocol_digest'].startswith(digest12):
            raise ValueError(f'cell {cell["id"]} carries a foreign protocol digest')
        if gate['arm'] != cell['arm'] or int(gate['optimizer_seed']) != int(cell['optimizer_seed']) \
                or gate['condition'] != cell['condition']:
            raise ValueError(f'cell identity drift at {cell["id"]}')
        if int(gate['count']) != int(cell['count']):
            raise ValueError(f'cell {cell["id"]} reset count drifted')
        rows[cell['id']] = gate
    return rows


def per_condition_rates(rows, cells):
    """success/valid per model per condition; eligibility from the frozen 40/50 rule."""
    from research.generalization import rc0_protocol as protocol

    rates = {}
    ineligible = []
    for cell in cells:
        gate = rows[cell['id']]
        valid, successes = int(gate['valid']), int(gate['successes'])
        if valid < protocol.MIN_VALID_PER_CELL:
            ineligible.append({'cell': cell['id'], 'valid': valid,
                               'required': protocol.MIN_VALID_PER_CELL})
            continue
        if successes > valid:
            raise ValueError(f'cell {cell["id"]} reports more successes than valid resets')
        rates[(cell['arm'], cell['optimizer_seed'], cell['condition'])] = successes / valid
    return rates, ineligible


def paired_effects(rates, optimizer_seeds):
    """dG_k / dH_k per seed and their equal-weight means; refuses incomplete pairs."""
    d_g, d_h = {}, {}
    for seed in optimizer_seeds:
        shifted = []
        for condition in SHIFTED:
            try:
                shifted.append(rates[('EE_REL', seed, condition)]
                               - rates[('ABS', seed, condition)])
            except KeyError as exc:
                raise ValueError(f'incomplete paired cell for seed {seed}: {exc}') from None
        d_g[seed] = sum(shifted) / len(shifted)
        try:
            d_h[seed] = rates[('EE_REL', seed, 'home')] - rates[('ABS', seed, 'home')]
        except KeyError as exc:
            raise ValueError(f'missing home cell for seed {seed}: {exc}') from None
    return {'dG_per_seed': d_g, 'dH_per_seed': d_h,
            'mean_dG': sum(d_g.values()) / len(d_g),
            'mean_dH': sum(d_h.values()) / len(d_h),
            'both_dG_positive': all(value > 0 for value in d_g.values()),
            'pooling_note': 'per-model-per-condition rates first, equal weight second; '
                            'no shifted pooling, no full-matrix pooling'}


def apply_gate(effects, ineligible, cfg):
    """The frozen investment gate (plan §6.5), applied once, on the registered fields."""
    from research.generalization import rc0_protocol as protocol

    gate = protocol.GATE
    checks = {
        'all_cells_complete': not ineligible,
        'mean_dG': effects['mean_dG'] * 100 >= gate['mean_dG_min_pp'],
        'both_dG_positive': effects['both_dG_positive'] or not gate['require_both_dG_positive'],
        'mean_dH': effects['mean_dH'] * 100 >= gate['mean_dH_min_pp'],
    }
    if not checks['all_cells_complete']:
        verdict = 'TECHNICALLY_INADMISSIBLE'
    elif checks['mean_dG'] and checks['both_dG_positive'] and checks['mean_dH']:
        verdict = 'ADVANCE_TO_RC1_DESIGN'
    elif checks['mean_dG'] and checks['both_dG_positive'] and not checks['mean_dH']:
        verdict = 'OBSERVED_HOME_TRADEOFF'
    else:
        verdict = 'CLOSE_RC0_AT_THIS_BUDGET'
    return {'verdict': verdict, 'checks': checks,
            'mean_dG_pp': effects['mean_dG'] * 100, 'mean_dH_pp': effects['mean_dH'] * 100,
            'dG_per_seed_pp': {str(k): v * 100 for k, v in effects['dG_per_seed'].items()},
            'dH_per_seed_pp': {str(k): v * 100 for k, v in effects['dH_per_seed'].items()},
            'ineligible_cells': ineligible,
            'gate': gate,
            'claim_limit': 'two optimizer seeds, one historical pool; no significance claim, '
                           'no independent-confirmation claim, no third seed after a close'}


def analyse(run_root, cfg):
    """Full M04 read: cells -> rates -> effects -> verdict.  Raises on any gap."""
    from research.generalization import rc0_protocol as protocol

    digest = protocol.protocol_digest(cfg)
    cells = protocol.evaluation_cells(cfg, digest12=digest[:12])
    rows = collect_cells(run_root, cells, digest[:12])
    rates, ineligible = per_condition_rates(rows, cells)
    if not rates and not ineligible:
        raise ValueError('no eligible cell produced a rate; refusing an empty analysis')
    if ineligible:
        # Any ineligible cell makes the registered 2x2x5 design incomplete: no effect
        # numbers may be computed from a subset, because that silently changes the
        # denominators the frozen gate was written for.
        decision = {'verdict': 'TECHNICALLY_INADMISSIBLE',
                    'checks': {'all_cells_complete': False},
                    'ineligible_cells': ineligible,
                    'claim_limit': 'no effect numbers are computed from an incomplete '
                                   'design; complete the missing cells or stop'}
    else:
        effects = paired_effects(rates, cfg['optimizer_seeds'])
        decision = apply_gate(effects, ineligible, cfg)
    return {'cells': {key: {'arm': gate['arm'], 'optimizer_seed': gate['optimizer_seed'],
                            'condition': gate['condition'], 'valid': gate['valid'],
                            'successes': gate['successes'],
                            'excluded_reset_seeds': gate.get('excluded_reset_seeds', []),
                            'invalid_count': gate.get('invalid_count')}
                      for key, gate in rows.items()},
            'rates': {f'{arm}|{seed}|{condition}': rate
                      for (arm, seed, condition), rate in rates.items()},
            'decision': decision}
