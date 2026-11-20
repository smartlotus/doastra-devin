"""N9 spatial response reporting: aggregate a frozen matrix into estimands, never into a verdict hunt.

Specification section 6 of plans/20260921_n9_spatial_design/SPATIAL_EXPERIMENT_PLAN.md. This module is
the analysis half of the study and imports nothing GPU-related, so it runs on a rehearsal, on a partial
matrix that stopped, and on the synthetic fixtures in tests/test_n9_spatial_contract.py.

What it computes, and what it refuses to:

  marginal     per cell: attempted, initial-success exclusions, technical failures, valid, successes,
               and a Wilson interval named as a conditional model-based interval on episode counts.
  paired       shifted minus home on the intersection of jointly valid reset keys, with the exclusions
               on both sides printed beside it. Rates with different denominators are never compared as
               if they were paired.
  directional  the equal-weight mean of the four signed axis directions at 10 mm and at 20 mm, with
               every constituent denominator and every direction-specific estimate kept visible. A
               radius summary is a weighted mean of four estimates, not eight or forty observations.
  sensitivity  a paired batch-block bootstrap for the batched family: the ten frozen reset blocks are
               resampled with home, shift, direction and slot membership held together, denominators
               recomputed on every draw, 10,000 replicates under a recorded analysis seed. Draws whose
               denominator is zero are counted and reported as undefined, never silently replaced.

There is no confirmatory p-value family here, no practical-success threshold, no interpolation between
grid points and no claim that an undetected difference is an equivalence. A final report refuses a
matrix that is not complete: it says which cells are missing rather than reporting the survivors as the
study.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))

from spatial.core import inside, read_json, wilson, digest, file_hash  # noqa: E402
from spatial.workflow import verify_records  # noqa: E402
import n9_spatial_eval as n9  # noqa: E402

ANALYSIS_SEED = 20260921
BOOTSTRAP_REPLICATES = 10000
BLOCK_SIZE = 10
ANALYSIS_VERSION = 'n9-report-v2'


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


# --------------------------------------------------------------------------- reading a run


def cell_records(run: Path, cell: dict, config: dict, frozen=None) -> dict:
    """Reconcile each cell with its jobs and independently verify every committed trace."""
    directory = run / cell['id']
    gate_path = directory / 'gate.json'
    out = {'cell': cell['id'], 'model_id': cell['model_id'], 'condition_id': cell['condition_id'],
           'gate': 'NO_GATE', 'attempted': 0, 'valid': 0, 'successes': 0, 'excluded': [],
           'errors': [], 'unexpected': [], 'episodes': {}, 'elapsed_s': None,
           'jobs_hash': None, 'checkpoint': None, 'missing': [], 'input_hashes': {},
           'reset_blocks': [], 'integrity_verified': False}
    if not directory.is_dir():
        return out
    try:
        model = n9.model_of(config, cell['model_id'])
        identity = read_json(directory / 'manifest.json')
        expected = n9.cell_identity(config, cell, model,
                                   n9.condition_of(config, cell['condition_id']),
                                   {'processors': (frozen['checkpoints'][model['id']]['processors']
                                                   if frozen else identity['processors']),
                                    'code': frozen['code_fingerprint'] if frozen else identity['code'],
                                    'seed_base': config['evaluation']['seed_base'],
                                    'count': config['evaluation']['count_per_cell']})
        if identity != expected:
            raise ValueError('cell manifest differs from the frozen evaluation identity')
        jobs = n9.cell_jobs(expected, model['mode'])
        if read_json(directory / 'jobs.json') != jobs:
            raise ValueError('job table differs from the frozen identity')
        batches = n9.batch_plan(jobs, model['batch'])
        if read_json(directory / 'batches.json') != batches:
            raise ValueError('batch table differs from the frozen membership')
        seeds = [job['seed'] for job in jobs]
        out['reset_blocks'] = [seeds[i:i + BLOCK_SIZE] for i in range(0, len(seeds), BLOCK_SIZE)]
        paths = {path.stem: path for path in (directory / 'episodes').glob('*.json')}
        out['attempted'] = len(paths)
        out['missing'] = [job['key'] for job in jobs if job['key'] not in paths]
        audit = verify_records(directory, jobs)
        out['errors'] = [error for error in audit['errors'] if error['key'] not in out['missing']]
        out['unexpected'] = audit['unexpected']
        bad = {error['key'] for error in audit['errors']}
        for job in jobs:
            if job['key'] in bad:
                continue
            row = read_json(paths[job['key']])
            if row['seed'] in out['episodes']:
                raise ValueError('duplicate verified reset seed')
            out['episodes'][row['seed']] = {key: row[key] for key in (
                'success', 'valid', 'steps', 'timeout', 'final_dxy', 'final_yaw_error_deg', 'key')}
            trace = inside(directory, directory / row['trace'])
            out['input_hashes'][str(trace.relative_to(run))] = row['trace_sha256']
        out['valid'], out['successes'] = audit['valid'], audit['successes']
        out['excluded'] = sorted(seed for seed, row in out['episodes'].items() if not row['valid'])
        out['jobs_hash'], out['checkpoint'] = digest(jobs), model['checkpoint']
        gate = read_json(gate_path) if gate_path.is_file() else None
        if gate is not None:
            for field in ('expected', 'observed', 'valid', 'successes', 'verdict', 'errors', 'unexpected'):
                if gate.get(field) != audit[field]:
                    out['errors'].append({'error': f'gate {field} disagrees with rederived records'})
            if (gate.get('jobs_hash') != digest(jobs)
                    or gate.get('excluded_reset_seeds') != out['excluded']
                    or gate.get('checkpoint') != model['checkpoint']):
                out['errors'].append({'error': 'gate identity or exclusions disagree'})
        out['integrity_verified'] = (audit['verdict'] == 'PASS' and not out['errors'])
        out['gate'] = ('PASS' if gate is not None and out['integrity_verified'] else
                       'FAIL' if gate is not None else 'NO_GATE')
        elapsed = directory / 'elapsed.json'
        if elapsed.is_file():
            out['elapsed_s'] = read_json(elapsed)['seconds']
        for path in [directory / name for name in ('manifest.json', 'jobs.json', 'batches.json',
                                                   'gate.json', 'elapsed.json')] + list(paths.values()):
            if path.is_file():
                out['input_hashes'][str(path.relative_to(run))] = file_hash(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        out['gate'] = 'FAIL'
        out['errors'].append({'error': str(exc)})
    return out


def collect(run: Path, config: dict, frozen=None) -> list:
    kinds = {row['id']: row['kind'] for row in config['conditions']}
    cells = n9.matrix(config)
    out = []
    for cell in cells:
        record = cell_records(run, cell, config, frozen)
        # The condition kind travels with the record so an analysis can tell a joint displacement from
        # a target-only one without re-reading the config: they answer different questions and the
        # paired estimand treats them differently.
        record['kind'] = kinds.get(cell['condition_id'], '')
        out.append(record)
    return out


# --------------------------------------------------------------------------- estimands


def marginal(cell: dict) -> dict:
    """The count is the evidence; the interval is a conditional model-based supplement."""
    if cell['valid']:
        low, high = wilson(cell['successes'], cell['valid'])
        rate = cell['successes'] / cell['valid']
    else:
        rate, low, high = None, None, None
    return {'cell': cell['cell'], 'model_id': cell['model_id'], 'condition_id': cell['condition_id'],
            'attempted': cell['attempted'], 'excluded_initial_success': len(cell['excluded']),
            'excluded_reset_seeds': ' '.join(str(seed) for seed in cell['excluded']),
            'technical_failures': len(cell['errors']) + len(cell['unexpected']),
            'missing_records': len(cell.get('missing', [])),
            'valid': cell['valid'], 'successes': cell['successes'],
            'marginal_rate': rate, 'wilson_lo': low, 'wilson_hi': high,
            'interval_note': 'Wilson 95% conditional on episode independence; the shared batch RNG and '
                             'the shared reset window make that assumption approximate',
            'gate': cell['gate'], 'elapsed_s': cell['elapsed_s']}


def paired(home: dict, shifted: dict) -> dict:
    """Shifted minus home on the resets that are valid in both cells."""
    both = sorted(set(home['episodes']) & set(shifted['episodes']))
    eligible = [seed for seed in both
                if home['episodes'][seed]['valid'] and shifted['episodes'][seed]['valid']]
    gain = sum(1 for seed in eligible if shifted['episodes'][seed]['success']
               and not home['episodes'][seed]['success'])
    loss = sum(1 for seed in eligible if home['episodes'][seed]['success']
               and not shifted['episodes'][seed]['success'])
    n = len(eligible)
    difference = (gain - loss) / n if n else None
    return {'model_id': shifted['model_id'], 'condition_id': shifted['condition_id'],
            'pairs': n, 'gain': gain, 'loss': loss,
            'risk_difference': difference,
            'home_successes': sum(1 for seed in eligible if home['episodes'][seed]['success']),
            'shifted_successes': sum(1 for seed in eligible if shifted['episodes'][seed]['success']),
            'home_only_in_valid': sorted(set(home['episodes']) - set(both)),
            'shifted_only_in_valid': sorted(set(shifted['episodes']) - set(both)),
            'excluded_in_home': [seed for seed in home['excluded'] if seed not in eligible],
            'excluded_in_shifted': [seed for seed in shifted['excluded'] if seed not in eligible],
            'home_denominator': home['valid'], 'shifted_denominator': shifted['valid'],
            'both_present': len(both),
            'undefined': n == 0,
            'note': 'the paired estimand is computed on the intersection; the two marginal rates above '
                    'it have their own denominators and are not compared as if paired'}


def directional_means(rows: list, config: dict) -> list:
    """Weight 1/4 over the four signed axis directions at each radius, with every denominator shown."""
    by_model = {}
    for row in rows:
        by_model.setdefault(row['model_id'], {})[row['condition_id']] = row
    radius = {condition['id']: condition.get('radius_mm') for condition in config['conditions']}
    axes = {condition['id']: condition.get('axis') for condition in config['conditions']}
    joint = [name for name, kind in ((c['id'], c['kind']) for c in config['conditions'])
             if kind == 'joint']
    out = []
    for model, conditions in sorted(by_model.items()):
        for size in sorted({radius[name] for name in joint if radius.get(name)}):
            members = [name for name in joint if radius.get(name) == size]
            estimates = []
            for name in sorted(members):
                row = conditions.get(name)
                value = None if row is None else row['risk_difference']
                estimates.append({'condition': name, 'axis': axes.get(name),
                                  'risk_difference': value, 'pairs': None if row is None else row['pairs'],
                                  'gain': None if row is None else row['gain'],
                                  'loss': None if row is None else row['loss']})
            usable = [item for item in estimates if item['risk_difference'] is not None]
            mean = (sum(item['risk_difference'] for item in usable) / 4
                    if len(usable) == len(estimates) == 4 else None)
            out.append({'model_id': model, 'radius_mm': size, 'weights': 'equal, 1/4 per direction',
                        'directions_resolved': len(usable), 'directions_expected': 4,
                        'mean_risk_difference': mean,
                        'constituents': estimates,
                        'note': 'a mean of four condition-specific paired estimates; the four directions '
                                'of one model are not four independent observations, and no monotonicity '
                                'or radial symmetry is assumed'})
    return out


def block_tables(cells: dict, config: dict) -> dict:
    """Per-block, per-direction discordance and pair counts, the input to the block bootstrap.

    Blocks are the frozen groups of ten consecutive reset seeds the batch table registered, so a
    resampled block carries the shared RNG stream it was actually drawn under, together with its home
    and shifted slots.
    """
    home = cells.get('home')
    if home is None:
        return {}
    seeds = sorted(home['episodes'])
    blocks = home.get('reset_blocks') or [seeds[index:index + BLOCK_SIZE]
                                         for index in range(0, len(seeds), BLOCK_SIZE)]
    tables = {}
    for name, shifted in cells.items():
        if name == 'home' or shifted.get('kind') != 'joint':
            continue
        per_block = []
        for block in blocks:
            pairs = gain = loss = 0
            for seed in block:
                first, second = home['episodes'].get(seed), shifted['episodes'].get(seed)
                if not first or not second or not first['valid'] or not second['valid']:
                    continue
                pairs += 1
                gain += int(second['success'] and not first['success'])
                loss += int(first['success'] and not second['success'])
            per_block.append({'pairs': pairs, 'gain': gain, 'loss': loss})
        tables[name] = {'blocks': per_block, 'block_seeds': blocks}
    return tables


def bootstrap_directional(tables: dict, replicates: int = BOOTSTRAP_REPLICATES,
                          seed: int = ANALYSIS_SEED) -> dict:
    """Resample the frozen reset blocks and recompute the directional mean on every draw."""
    if not tables:
        return {'replicates': 0, 'note': 'no joint condition to bootstrap'}
    counts = len(next(iter(tables.values()))['blocks'])
    if counts == 0:
        return {'replicates': 0, 'blocks': 0, 'draws_undefined_empty_denominator': 0,
                'percentile_2_5': None, 'percentile_97_5': None,
                'note': 'the cells recorded no reset blocks to resample; no sensitivity interval is '
                        'reported rather than an interval over nothing'}
    generator = np.random.default_rng(seed)
    names = sorted(tables)
    arrays = {name: np.array([[block['gain'] - block['loss'], block['pairs']] for block in
                              tables[name]['blocks']], dtype=float) for name in names}
    draws = generator.integers(0, counts, size=(replicates, counts))
    values, undefined = [], 0
    for draw in draws:
        parts = []
        for name in names:
            picked = arrays[name][draw]
            total_pairs = picked[:, 1].sum()
            if total_pairs <= 0:
                parts = None
                break
            parts.append((picked[:, 0].sum() / total_pairs))
        if parts is None:
            undefined += 1
            continue
        values.append(float(np.mean(parts)))
    if not values:
        return {'replicates': replicates, 'analysis_seed': seed,
                'draws_undefined_empty_denominator': undefined, 'blocks': counts,
                'percentile_2_5': None, 'percentile_97_5': None,
                'note': 'every draw had an empty denominator; no interval is reported'}
    ordered = np.array(values)
    low, high = np.percentile(ordered, [2.5, 97.5])
    return {'method': 'paired block bootstrap over the frozen reset blocks, resampled with replacement',
            'replicates': replicates, 'analysis_seed': seed, 'blocks': counts,
            'block_size': BLOCK_SIZE, 'conditions_held_together': sorted(names),
            'draws_undefined_empty_denominator': undefined,
            'percentile_2_5': None, 'percentile_97_5': None,
            'point_estimate_risk_difference': float(np.mean([
                (arrays[name][:, 0].sum() / arrays[name][:, 1].sum()) for name in names])),
            'bootstrap_mean': float(ordered.mean()), 'bootstrap_sd': float(ordered.std(ddof=1)),
            'percentile_2_5': float(low), 'percentile_97_5': float(high),
            'caveat': 'ten blocks is a small resampling unit and the intervals are approximate; the '
                      'batched family shares one RNG stream per block by design, which is exactly why '
                      'the block, not the episode, is the unit'}


def sensitivity_by_family(cells: dict, config: dict, model_id: str) -> dict:
    """The batch-block bootstrap for one model, with the unit named for how that model ran.

    ACT and Diffusion are read on the same reset blocks so the two families can be compared on one
    basis, but only the batched family actually shares an RNG stream within a block, and the report
    says which is which rather than quoting one caveat for both.
    """
    tables = block_tables(cells, config)
    payload = bootstrap_directional(tables)
    model = n9.model_of(config, model_id)
    payload['model_id'] = model_id
    payload['by_radius'] = []
    for radius in sorted({row.get('radius_mm') for row in config['conditions'] if row['kind'] == 'joint'}):
        names = {row['id'] for row in config['conditions']
                 if row['kind'] == 'joint' and row.get('radius_mm') == radius}
        part = (bootstrap_directional({key: value for key, value in tables.items() if key in names})
                if len(names) == 4 else {'replicates': 0, 'percentile_2_5': None,
                                        'percentile_97_5': None,
                                        'note': 'four registered directions required for a radius summary'})
        payload['by_radius'].append(dict(part, radius_mm=radius))
    payload['unit'] = ('block of ten consecutive reset seeds, which is also the shared RNG unit for '
                       'this batched family' if model['batch'] > 1 else
                       'the same reset blocks, so the two families are read on one basis; ACT runs one '
                       'environment at a time, so its blocks are a grouping of convenience and not a '
                       'shared RNG stream')
    return payload


# --------------------------------------------------------------------------- assembly


def report(run: Path, config: dict, final: bool) -> dict:
    frozen_path = run / 'frozen_protocol.json'
    frozen = read_json(frozen_path) if frozen_path.is_file() else None
    if frozen is not None:
        if (frozen.get('schema') != 'n9-frozen-protocol-v1' or frozen.get('verdict') != 'PASS'
                or frozen.get('config') != config
                or frozen.get('cells') != n9.matrix(config)
                or frozen.get('matrix_digest') != n9.matrix_digest(config, n9.matrix(config))):
            raise ValueError('report configuration or matrix differs from the frozen protocol')
    elif final:
        raise ValueError('a final report refuses an incomplete matrix without a frozen protocol')
    cells = collect(run, config, frozen)
    expected_cells = {cell['id'] for cell in n9.matrix(config)}
    actual_cells = [cell['cell'] for cell in cells]
    if len(actual_cells) != len(expected_cells) or set(actual_cells) != expected_cells:
        raise ValueError('collected cell membership differs from the planned matrix')
    for cell in cells:
        if cell['gate'] == 'PASS' and (not cell.get('integrity_verified')
                or len(cell['episodes']) != config['evaluation']['count_per_cell']
                or cell['attempted'] != len(cell['episodes'])
                or cell['valid'] != sum(row['valid'] for row in cell['episodes'].values())
                or cell['successes'] != sum(row['valid'] and row['success']
                                           for row in cell['episodes'].values())):
            cell['gate'] = 'FAIL'
            cell['errors'].append({'error': 'final counts or raw integrity evidence disagree'})
    by_model = {}
    for cell in cells:
        by_model.setdefault(cell['model_id'], {})[cell['condition_id']] = cell
    marginals = [marginal(cell) for cell in cells]
    contrasts = []
    for model_id, conditions in sorted(by_model.items()):
        home = conditions.get('home')
        if home is None:
            continue
        for name, shifted in sorted(conditions.items()):
            if name == 'home':
                continue
            row = paired(home, dict(shifted, kind=kind_of(config, name)))
            row['model_id'] = model_id
            contrasts.append(row)
    directions = directional_means(contrasts, config)
    missing = [cell['cell'] for cell in cells if cell['gate'] != 'PASS']
    technical = [cell['cell'] for cell in cells
                 if cell['errors'] or cell['unexpected'] or cell['gate'] == 'NO_GATE']
    inputs = {path: value for cell in cells for path, value in cell.get('input_hashes', {}).items()}
    if frozen:
        inputs['frozen_protocol.json'] = file_hash(frozen_path)
    payload = {'generated': now(), 'protocol': n9.PROTOCOL, 'run': str(run),
               'analysis_version': ANALYSIS_VERSION, 'input_hashes': inputs,
               'analysis_sources': {Path(__file__).name: file_hash(Path(__file__)),
                                    'n9_spatial_eval.py': file_hash(Path(n9.__file__)),
                                    'spatial/workflow.py': file_hash(ROOT / 'src/spatial/workflow.py'),
                                    'spatial/core.py': file_hash(ROOT / 'src/spatial/core.py')},
               'matrix_digest': n9.matrix_digest(config, n9.matrix(config)),
               'training_support': frozen.get('demonstration_support') if frozen else None,
               'config_conditions': config['conditions'],
               'evidence_scope': 'formal' if frozen else 'development/non-formal',
               'mode': 'final' if final else 'partial',
               'cells_expected': config['evaluation']['num_cells'],
               'cells_pass': config['evaluation']['num_cells'] - len(missing),
               'cells_missing_or_failed': missing, 'cells_with_technical_failures': technical,
               'episodes_attempted': sum(cell['attempted'] for cell in cells),
               'episodes_expected': config['evaluation']['num_episodes'],
               'episodes_excluded_initial_success': sum(len(cell['excluded']) for cell in cells),
               'cell_integrity': [{key: cell.get(key) for key in
                                   ('cell', 'gate', 'integrity_verified', 'missing', 'errors', 'unexpected')}
                                  for cell in cells],
               'marginals': marginals, 'paired_contrasts': contrasts,
               'directional_means': directions,
               'block_sensitivity': [sensitivity_by_family(conditions, config, model_id)
                                     for model_id, conditions in sorted(by_model.items())],
               'claim_scope': config['analysis']['claim_scope'],
               'no_confirmatory_p_value_family': config['analysis']['confirmatory_p_value_family'] is None,
               'no_success_threshold_registered':
                   config['analysis']['operational_success_threshold'] is None}
    if final and (missing or payload['episodes_attempted'] != payload['episodes_expected']):
        raise ValueError(f'a final report refuses an incomplete matrix: {len(missing)} of '
                         f'{payload["cells_expected"]} cells are not PASS: {missing[:8]}. Produce a '
                         'partial report instead, naming what stopped.')
    payload['family_descriptive'] = []
    for policy in sorted({model['policy'] for model in config['models']}):
        model_ids = {model['id'] for model in config['models'] if model['policy'] == policy}
        for condition in config['conditions']:
            estimates = [row['marginal_rate'] for row in marginals
                         if row['model_id'] in model_ids and row['condition_id'] == condition['id']]
            complete = bool(estimates) and all(value is not None for value in estimates)
            payload['family_descriptive'].append({
                'policy': policy, 'condition_id': condition['id'], 'models': sorted(model_ids),
                'mean': float(np.mean(estimates)) if complete else None,
                'min': min(estimates) if complete else None,
                'max': max(estimates) if complete else None,
                'note': 'fixed-checkpoint descriptive mean/range; no model-population interval'})
    return payload


def kind_of(config: dict, condition_id: str) -> str:
    for row in config['conditions']:
        if row['id'] == condition_id:
            return row['kind']
    return ''


def write_outputs(out: Path, payload: dict) -> list:
    written = []
    out = inside(ROOT, out)
    out.mkdir(parents=True, exist_ok=False)
    with open(out / 'CELL_COMPLETENESS.csv', 'w', newline='', encoding='utf-8') as handle:
        fields = [key for key in payload['marginals'][0]]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(payload['marginals'])
    written.append(out / 'CELL_COMPLETENESS.csv')
    with open(out / 'RESPONSE_CURVES.csv', 'w', newline='', encoding='utf-8') as handle:
        fields = ['model_id', 'condition_id', 'kind', 'axis', 'radius_mm', 'marginal_rate', 'valid',
                  'successes', 'wilson_lo', 'wilson_hi', 'risk_difference', 'pairs', 'gain', 'loss']
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        marginals = {}
        for row in payload['marginals']:
            marginals.setdefault(row['model_id'], {})[row['condition_id']] = row
        contrasts = {(row['model_id'], row['condition_id']): row
                     for row in payload['paired_contrasts']}
        for condition in payload['config_conditions']:
            for model_id in sorted(marginals):
                row = marginals[model_id].get(condition['id'])
                if row is None:
                    continue
                contrast = contrasts.get((model_id, condition['id']))
                writer.writerow({
                    'model_id': model_id, 'condition_id': condition['id'],
                    'kind': condition['kind'], 'axis': condition.get('axis'),
                    'radius_mm': condition.get('radius_mm'),
                    'marginal_rate': row['marginal_rate'], 'valid': row['valid'],
                    'successes': row['successes'], 'wilson_lo': row['wilson_lo'],
                    'wilson_hi': row['wilson_hi'],
                    'risk_difference': None if contrast is None else contrast['risk_difference'],
                    'pairs': None if contrast is None else contrast['pairs'],
                    'gain': None if contrast is None else contrast['gain'],
                    'loss': None if contrast is None else contrast['loss']})
    written.append(out / 'RESPONSE_CURVES.csv')
    with open(out / 'PAIRED_CONTRASTS.csv', 'w', newline='', encoding='utf-8') as handle:
        fields = ['model_id', 'condition_id', 'pairs', 'gain', 'loss', 'risk_difference',
                  'home_denominator', 'shifted_denominator', 'both_present', 'excluded_in_home',
                  'excluded_in_shifted', 'home_only_in_valid', 'shifted_only_in_valid', 'undefined']
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in payload['paired_contrasts']:
            row = dict(row)
            for key in ('excluded_in_home', 'excluded_in_shifted', 'home_only_in_valid',
                        'shifted_only_in_valid'):
                row[key] = ' '.join(str(value) for value in row.get(key) or [])
            writer.writerow(row)
    written.append(out / 'PAIRED_CONTRASTS.csv')
    return written


def figures(out: Path, payload: dict) -> list:
    """Plot every registered model and direction, including missing results."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    models = sorted({row['model_id'] for row in payload['marginals']})
    conditions = [row['id'] for row in payload['config_conditions']]
    rates = {(r['model_id'], r['condition_id']): r for r in payload['marginals']}
    contrasts = {(r['model_id'], r['condition_id']): r for r in payload['paired_contrasts']}
    written = []
    for name, names, values, title, cmap, lo, hi in (
            ('absolute_success.png', conditions, rates, 'Absolute success (%)', 'viridis', 0, 100),
            ('paired_direction_effects.png', conditions[1:], contrasts,
             'Shifted minus home (percentage points)', 'RdBu', -100, 100)):
        key = 'marginal_rate' if name.startswith('absolute') else 'risk_difference'
        matrix = np.array([[np.nan if values.get((m, c), {}).get(key) is None else
                            100 * values[m, c][key] for c in names] for m in models])
        fig, ax = plt.subplots(figsize=(max(10, len(names) * .85), max(3.5, len(models) * .65)))
        color = plt.get_cmap(cmap).copy()
        color.set_bad('#e5e7eb')
        display = ax.imshow(np.ma.masked_invalid(matrix), aspect='auto', cmap=color, vmin=lo, vmax=hi)
        ax.set_xticks(range(len(names)), names, rotation=40, ha='right', fontsize=8)
        ax.set_yticks(range(len(models)), models, fontsize=9)
        for y, model in enumerate(models):
            for x, condition in enumerate(names):
                value = matrix[y, x]
                row = values.get((model, condition), {})
                denom = row.get('valid') if key == 'marginal_rate' else row.get('pairs')
                label = 'missing' if np.isnan(value) else f'{value:.1f}\nn={denom}'
                ax.text(x, y, label, ha='center', va='center', fontsize=7,
                        color='white' if key == 'marginal_rate' and not np.isnan(value) and value < 45
                        else 'black')
        ax.set_title(f'{title}\n{payload["evidence_scope"]}, {payload["mode"]}', fontsize=11)
        fig.colorbar(display, ax=ax, shrink=.7)
        fig.tight_layout()
        path = out / name
        fig.savefig(path, dpi=160)
        plt.close(fig)
        written.append(path)
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, len(models) * .6)), sharey=True)
    sensitivity = {row['model_id']: row for row in payload['block_sensitivity']}
    for ax, radius in zip(axes, (10, 20)):
        ax.axvline(0, color='#9ca3af', linewidth=1)
        for index, model in enumerate(models):
            row = next((r for r in payload['directional_means']
                        if r['model_id'] == model and r['radius_mm'] == radius), {})
            point = row.get('mean_risk_difference')
            bounds = next((r for r in sensitivity[model].get('by_radius', [])
                           if r['radius_mm'] == radius), {})
            if point is not None:
                low, high = bounds.get('percentile_2_5'), bounds.get('percentile_97_5')
                if low is not None and high is not None:
                    ax.hlines(index, 100 * low, 100 * high, color='#2563eb', linewidth=2)
                ax.plot(100 * point, index, 'o', color='#111827')
            else:
                ax.text(.02, index, 'unresolved', transform=ax.get_yaxis_transform(), fontsize=8)
        ax.set_title(f'Joint translation: {radius} mm')
        ax.set_xlabel('Equal-direction mean difference (pp)')
        ax.set_yticks(range(len(models)), models, fontsize=9)
        ax.set_ylim(-.5, len(models) - .5)
        ax.grid(axis='x', alpha=.2)
    fig.suptitle('Paired batch-block sensitivity intervals (approximate 95%)\n'
                 f'{payload["evidence_scope"]}, {payload["mode"]}', fontsize=11)
    fig.tight_layout()
    path = out / 'radius_effects.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return written + [path]


def write_package(out: Path, payload: dict) -> list:
    paths = write_outputs(out, payload)
    paths += figures(out, payload)
    report_path = out / 'REPORT.json'
    report_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    paths.append(report_path)
    methods = (
        '# Methods\n\n'
        'Counts are rederived from job-bound episode records and checksum-verified traces. '
        'Formal inputs are matched against the stored frozen protocol; the current workspace '
        'configuration is not substituted for it. Missing and corrupt records are not policy misses.\n\n'
        'Success means distance <= 0.015 m and yaw error <= 5 degrees. Initial-success resets '
        'are excluded from the valid denominator and retained in the exclusion ledger. '
        'Paired differences use only jointly valid resets. Marginal Wilson intervals assume '
        'episode independence and are conditional model-based supplements.\n\n'
        'Joint translations and target-only translations are distinct estimands. At each radius, '
        'four signed axis directions receive weight 1/4. The paired bootstrap resamples frozen '
        'ten-reset blocks jointly across home and directions, with 10,000 draws and seed 20260921. '
        'Undefined draws are reported. ACT uses the same blocks for sensitivity, but does not share '
        'a within-batch policy RNG. Family means and ranges are descriptive, not population intervals.\n')
    limits = (
        '# Claims and limitations\n\n'
        f'Evidence scope: **{payload["evidence_scope"]}**. Report status: **{payload["mode"]}**.\n\n'
        'This estimates finite-grid conditional response for fixed checkpoints. It establishes no '
        'continuous generalization boundary, architecture ranking, deployment reliability or '
        'equivalence. Low home and shifted success can limit interpretation. Positive directional '
        'effects remain visible. Ten bootstrap blocks give approximate uncertainty. Optimizer seeds '
        'are not independent demonstration cohorts. Technical integrity does not establish a '
        'scientific hypothesis, and development rollouts are excluded from formal conclusions.\n')
    table = ['| Model | Condition | Success / valid | Attempted | Gate |',
             '|---|---|---:|---:|---|']
    table += [f'| {r["model_id"]} | {r["condition_id"]} | {r["successes"]}/{r["valid"]} | '
              f'{r["attempted"]} | {r["gate"]} |' for r in payload['marginals']]
    summary = (f'# N9 spatial response report\n\nScope: {payload["evidence_scope"]}; '
               f'status: {payload["mode"]}.\n\n'
               f'Verified PASS cells: {payload["cells_pass"]}/{payload["cells_expected"]}. '
               f'Observed episode files: {payload["episodes_attempted"]}/{payload["episodes_expected"]}. '
               f'Initial-success exclusions: {payload["episodes_excluded_initial_success"]}.\n\n'
               'Every registered cell is listed below, including missing or failed cells. '
               'See REPORT.json for integrity findings, denominators and bootstrap undefined draws.\n\n'
               + '\n'.join(table) + '\n\n'
               '![Absolute response](absolute_success.png)\n\n'
               '![Directional contrasts](paired_direction_effects.png)\n\n'
               '![Radius summaries](radius_effects.png)\n')
    tests = ('# Verification evidence\n\n'
             'This report independently reopens job-bound records and trace checksums. '
             'REPORT.json contains exact input hashes, analysis source hashes and per-cell results. '
             'Generating this report does not execute the software regression suite. '
             'The separate development test receipt records those results.\n')
    for name, text in [('METHODS.md', methods), ('CLAIMS_AND_LIMITATIONS.md', limits),
                       ('FINAL_REPORT.md', summary), ('TEST_EVIDENCE.md', tests),
                       ('TRAINING_SUPPORT_AUDIT.md', '# Training support\n\n' +
                        ('Frozen source audit follows.\n\n```json\n' +
                         json.dumps(payload['training_support'], indent=2) + '\n```\n'
                         if payload.get('training_support') else
                         'Development report: no formal training-support freeze is asserted. '
                         'Use the separate source audit when preparing the formal freeze.\n'))]:
        path = out / name
        path.write_text(text, encoding='utf-8')
        paths.append(path)
    manifest = {path.name: file_hash(path) for path in paths}
    (out / 'OUTPUT_HASHES.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    paths.append(out / 'OUTPUT_HASHES.json')
    (out / 'INDEX.md').write_text('# N9 report artifacts\n\n' + '\n'.join(
        f'- [{path.name}]({path.name})' for path in paths) + '\n', encoding='utf-8')
    return paths + [out / 'INDEX.md']


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='N9 spatial response report')
    parser.add_argument('--run', required=True)
    parser.add_argument('--config', default=None, help='optional identity check against frozen config')
    parser.add_argument('--development', action='store_true', help='non-formal evidence; never final')
    parser.add_argument('--out', default=None)
    parser.add_argument('--final', action='store_true',
                        help='refuse anything short of all 78 cells accounted for and PASS')
    args = parser.parse_args(argv)
    run = inside(ROOT, args.run)
    freeze_path = run / 'frozen_protocol.json'
    if args.development:
        if args.final or freeze_path.exists() or not args.config:
            raise ValueError('development reports need an explicit config and cannot be final or frozen')
        config = n9.rehearsal_view(n9.validate(read_json(inside(ROOT, args.config))))
    else:
        if not freeze_path.is_file():
            raise ValueError('formal reports require the run frozen_protocol.json')
        config = n9.validate(read_json(freeze_path)['config'])
        if args.config and read_json(inside(ROOT, args.config)) != config:
            raise ValueError('supplied config differs from the frozen protocol')
    payload = report(run, config, args.final)
    revision = digest({'inputs': payload['input_hashes'], 'sources': payload['analysis_sources'],
                       'matrix': payload['matrix_digest'], 'mode': payload['mode']})[:12]
    out = inside(ROOT, args.out) if args.out else (
        ROOT / config['outputs']['report_root'] / run.name / f'{ANALYSIS_VERSION}_{revision}')
    paths = write_package(out, payload)
    print(json.dumps({'run': str(run), 'mode': payload['mode'],
                      'cells_pass': payload['cells_pass'],
                      'cells_expected': payload['cells_expected'],
                      'episodes_attempted': payload['episodes_attempted'],
                      'missing': payload['cells_missing_or_failed'][:6],
                      'outputs': [str(path.relative_to(ROOT)) for path in paths]},
                     indent=1), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
