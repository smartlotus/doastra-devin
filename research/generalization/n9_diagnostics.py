"""Post-N9 P0 offline audit: transition ledger, rank stability, coincidence, trace sample.

Evidence source: the completed formal N9 run and its final package, read-only. Outcomes imported
here are development material for method design; their formal-stage provenance is not rewritten.
No rollout, training or GPU work is performed or implied by this module.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from .acquisition import aggregate_scores, allocate, paired_scores, raw_failure_scores
from .contracts import ROOT, digest, read_json

STAGE_ID = 'post-n9-p0-audit-v1'
RESAMPLE_SEED = 20260927
TRACE_CONDITIONS = ('home', 'joint_x_p020', 'target_y_m020', 'target_y_p020')
CLASSES = ('retained_success', 'gain', 'loss', 'both_fail')
METRIC_FIELDS = ('final_dxy', 'final_yaw_error_deg', 'coverage', 'steps', 'timeout')


def n9_module():
    import sys
    scripts = str(ROOT / 'scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import n9_spatial_eval as n9
    return n9


def import_formal_run(run, config_path, final_dir):
    """Reopen the completed formal N9 run and reconcile every episode row with the final package."""
    n9 = n9_module()
    run = n9.formal_run(n9.inside(ROOT, Path(run)))
    config_path = str(n9.inside(ROOT, Path(config_path)))
    config = n9.validate(read_json(config_path))
    final_dir = n9.inside(ROOT, Path(final_dir))
    report_path = final_dir / 'REPORT.json' if final_dir.name != 'REPORT.json' else final_dir
    if final_dir.name == 'REPORT.json':
        final_dir = final_dir.parent
    report = read_json(report_path)
    if report.get('mode') != 'final' or Path(report.get('run', '')) != run.resolve():
        raise ValueError('final report does not belong to this run')
    if report.get('cells_pass') != config['evaluation']['num_cells'] or \
            report.get('episodes_attempted') != config['evaluation']['num_episodes']:
        raise ValueError('final report is not the complete matrix for this protocol')
    outputs = read_json(final_dir / 'OUTPUT_HASHES.json')
    from .adapters import sha
    for name, expected in sorted(outputs.items()):
        if sha(final_dir / name) != expected:
            raise ValueError(f'final package output drift: {name}')
    models = {model['id']: model for model in config['models']}
    conditions = {row['id']: row for row in config['conditions']}
    rows, per_cell = [], {}
    for model_id in sorted(models):
        for condition_id in sorted(conditions):
            folder = run / f'eval9_{model_id}_{condition_id}'
            gate = read_json(folder / 'gate.json')
            if gate.get('verdict') != 'PASS' or gate.get('observed') != config['evaluation']['count_per_cell']:
                raise ValueError(f'non-PASS or incomplete cell cannot be imported: {folder.name}')
            if gate.get('model_id') != model_id or gate.get('condition', {}).get('id') != condition_id:
                raise ValueError(f'gate identity disagrees with its directory: {folder.name}')
            seen = {}
            for path in sorted((folder / 'episodes').glob('*.json')):
                row = read_json(path)
                seed = row['seed']
                if seed in seen:
                    raise ValueError(f'duplicate reset row in {folder.name}: {seed}')
                if row['repeat'] != 0 or row['condition'] != condition_id or row['variant'] != models[model_id]['mode']:
                    raise ValueError(f'episode identity disagrees with its cell: {path.name}')
                if type(row['valid']) is not bool or type(row['success']) is not bool:
                    raise ValueError(f'valid/success must be booleans: {path.name}')
                seen[seed] = row
            if len(seen) != config['evaluation']['count_per_cell']:
                raise ValueError(f'episode count differs from the registered cell size: {folder.name}')
            excluded = set(gate.get('excluded_reset_seeds') or [])
            if any(not seen[seed]['valid'] for seed in seen if seed not in excluded) or \
                    any(seen[seed]['valid'] for seed in excluded):
                raise ValueError(f'validity flags disagree with the excluded reset ledger: {folder.name}')
            successes = sum(seen[s]['success'] for s in seen if s not in excluded)
            if successes != gate.get('successes') or sum(1 for s in seen if s not in excluded) != gate.get('valid'):
                raise ValueError(f'gate counts disagree with episode rows: {folder.name}')
            per_cell[(model_id, condition_id)] = gate
            for seed, row in sorted(seen.items()):
                record = {'model_id': model_id, 'condition_id': condition_id,
                          'kind': conditions[condition_id]['kind'], 'reset_seed': seed,
                          'valid': row['valid'], 'success': row['success'],
                          'trace': row.get('trace'), 'initial_success': row.get('initial_success')}
                record.update({field: row.get(field) for field in METRIC_FIELDS})
                rows.append(record)
    _reconcile_curves(final_dir / 'RESPONSE_CURVES.csv', per_cell)
    payload = {'schema': 'post-n9-transition-audit-v1', 'research_track': 'L1',
               'stage': 'P0', 'split': 'development_for_method_design',
               'source_run': str(run.relative_to(ROOT)), 'source_config': str(Path(config_path).relative_to(ROOT)),
               'final_report': str(report_path.relative_to(ROOT)),
               'final_report_digest': digest(report), 'input_hash_entries': len(report.get('input_hashes', {})),
               'input_hash_audit': 'reused from the accepted final package; not rehashed here',
               'output_hashes_verified': len(outputs), 'cells': len(per_cell), 'records': rows,
               'models': sorted(models), 'conditions': sorted(conditions),
               'synthetic': False, 'execution_enabled': False,
               'limits': 'File and count reconciliation only; not a simulator replay. Outcomes are development '
                         'material for method design; no causal spatial claim follows.'}
    payload['identity'] = digest({k: v for k, v in payload.items() if k != 'identity'})
    return payload


def _reconcile_curves(csv_path, per_cell):
    """Cross-check per-cell gates against the final package's response-curve marginals."""
    expected = {}
    with open(csv_path, newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            expected[(row['model_id'], row['condition_id'])] = row
    mismatches = []
    for (model_id, condition_id), gate in sorted(per_cell.items()):
        row = expected.get((model_id, condition_id))
        if row is None:
            mismatches.append(f'{model_id}/{condition_id}: missing curve row')
        elif int(row['valid']) != gate['valid'] or int(row['successes']) != gate['successes']:
            mismatches.append(f'{model_id}/{condition_id}: marginal counts differ from gate')
    if len(expected) != len(per_cell):
        mismatches.append(f'curve rows {len(expected)} differ from cells {len(per_cell)}')
    if mismatches:
        raise ValueError('RESPONSE_CURVES.csv does not reconcile with cell gates: ' + '; '.join(mismatches[:5]))
    return {'schema': 'post-n9-curve-reconciliation-v1', 'rows': len(expected), 'verdict': 'RECONCILED'}


def _typed_outcomes(rows):
    """Strict boolean filter: a string-or-number flag is a contract error, not a truthy value."""
    outcomes = {}
    for row in rows:
        if type(row['valid']) is not bool or type(row['success']) is not bool:
            raise ValueError('valid/success must be booleans, not strings')
        if row['valid']:
            key = (row['model_id'], row['condition_id'], row['reset_seed'])
            if key in outcomes:
                raise ValueError(f'duplicate condition/reset outcome: {key}')
            outcomes[key] = row['success']
    return outcomes


def transition_table(payload):
    """All four binary home->condition states per model/shifted condition, with paired denominators.

    Target-only rows carry different eligibility intersections; their marginal denominators are
    reported alongside and are never silently pooled into joint-row comparisons.
    """
    outcomes = {}
    for (model_id, condition_id, seed), success in _typed_outcomes(payload['records']).items():
        outcomes.setdefault((model_id, condition_id), {})[seed] = success
    table = []
    for model in payload['models']:
        home = outcomes[model, 'home']
        for condition in payload['conditions']:
            if condition == 'home' or (model, condition) not in outcomes:
                continue
            shifted = outcomes[model, condition]
            kind = next(r['kind'] for r in payload['records']
                        if r['model_id'] == model and r['condition_id'] == condition)
            paired = sorted(home.keys() & shifted.keys())
            retained = sum(home[s] and shifted[s] for s in paired)
            loss = sum(home[s] and not shifted[s] for s in paired)
            gain = sum(not home[s] and shifted[s] for s in paired)
            both = sum(not home[s] and not shifted[s] for s in paired)
            anchors = retained + loss
            table.append({'model_id': model, 'condition_id': condition, 'kind': kind,
                          'target_only': kind == 'target', 'pairs': len(paired),
                          'home_success_pairs': anchors, 'retained_success': retained,
                          'gain': gain, 'loss': loss, 'both_fail': both,
                          'loss_home_rate': loss / anchors if anchors else None,
                          'loss_valid_rate': loss / len(paired) if paired else None,
                          'marginal_valid': len(shifted), 'marginal_successes': sum(shifted.values()),
                          'marginal_rate': sum(shifted.values()) / len(shifted) if shifted else None,
                          'eligibility_note': 'target-only rows have their own reset eligibility; paired '
                                              'denominators are intersections, not marginals'})
    return table


def _condition_outcomes(payload, model, condition):
    return {seed: success for (model_id, condition_id, seed), success
            in _typed_outcomes(payload['records']).items()
            if model_id == model and condition_id == condition}


def _n9_window(payload):
    seeds = sorted({row['reset_seed'] for row in payload['records']})
    return seeds[0], seeds[-1]


def _teacher_score_sets(payload, candidate_conditions, min_anchor_success):
    """Paired scores from each fixed ACT teacher checkpoint, over shared N9 outcomes."""
    n9_window = _n9_window(payload)
    act_teachers = [model for model in payload['models'] if model.startswith('act')]
    sets = []
    for teacher in act_teachers:
        rows = [{'condition': condition, 'reset_seed': seed, 'valid': True, 'success': success}
                for condition in ['home'] + sorted(candidate_conditions)
                for seed, success in sorted(_condition_outcomes(payload, teacher, condition).items())]
        set_payload = {'schema': 'paired-development-outcomes-v1', 'split': 'development',
                       'checkpoint_id': teacher, 'records': rows}
        sets.append({'checkpoint_id': teacher,
                     'scores': paired_scores(set_payload, ['home'] + sorted(candidate_conditions),
                                             n9_window, min_anchor_success)})
    return sets, act_teachers


def _raw_teacher_score_sets(payload, candidate_conditions):
    n9_window = _n9_window(payload)
    act_teachers = [model for model in payload['models'] if model.startswith('act')]
    sets = []
    for teacher in act_teachers:
        rows = [{'condition': condition, 'reset_seed': seed, 'valid': True, 'success': success}
                for condition in ['home'] + sorted(candidate_conditions)
                for seed, success in sorted(_condition_outcomes(payload, teacher, condition).items())]
        set_payload = {'schema': 'paired-development-outcomes-v1', 'split': 'development',
                       'checkpoint_id': teacher, 'records': rows}
        sets.append({'checkpoint_id': teacher,
                     'scores': raw_failure_scores(set_payload, ['home'] + sorted(candidate_conditions), n9_window)})
    return sets


def rank_allocations(payload, candidate_conditions, budget, max_per_cell, min_anchor_success=5,
                     aggregation='conservative_mean'):
    """The three selection rules at one demonstration budget over the registered candidates.

    Balanced is the uniform quota baseline; raw and paired aggregate the two fixed ACT teacher
    checkpoints equally. Home slots are fixed by the protocol and not part of this contest.
    """
    if len(candidate_conditions) != len(set(candidate_conditions)) or 'home' in candidate_conditions:
        raise ValueError('unique shifted candidate conditions required')
    paired_sets, act_teachers = _teacher_score_sets(payload, candidate_conditions, min_anchor_success)
    raw_sets = _raw_teacher_score_sets(payload, candidate_conditions)
    paired_agg = aggregate_scores(paired_sets, aggregation)
    raw_agg = aggregate_scores(raw_sets, aggregation)
    proposals = {}
    for rule, aggregated in (('balanced', None), ('raw_failure', raw_agg), ('paired_risk', paired_agg)):
        scores = aggregated['scores'] if aggregated is not None else [
            {'condition': c, 'score': 0.0, 'status': 'UNIFORM_BASELINE'} for c in sorted(candidate_conditions)]
        proposals[rule] = allocate(scores, budget, home_fraction=0, max_per_cell=max_per_cell,
                                   strategy='uniform' if rule == 'balanced' else rule)
        proposals[rule]['aggregated_scores'] = aggregated['scores'] if aggregated is not None else None
    proposals['teacher_inputs'] = {'teachers': act_teachers, 'aggregation': aggregation,
                                   'paired': paired_agg, 'raw': raw_agg,
                                   'window': list(_n9_window(payload))}
    return proposals


def block_resample(payload, candidate_conditions, budget, max_per_cell, min_anchor_success=5,
                   blocks=10, replicates=2000, aggregation='conservative_mean'):
    """Joint block resampling of reset blocks across conditions; rank and quota variability.

    Blocks are resampled once and applied to every condition simultaneously, preserving the
    within-reset coupling. Rank-order frequencies and allocation variation are reported instead of
    a single winning direction; the Wilson endpoint remains a heuristic under this batch dependence.
    """
    seeds = sorted({row['reset_seed'] for row in payload['records']})
    if len(seeds) % blocks:
        raise ValueError('reset seeds do not split into equal blocks')
    size = len(seeds) // blocks
    partitions = [set(seeds[i * size:(i + 1) * size]) for i in range(blocks)]
    rng = random.Random(RESAMPLE_SEED)
    tally = {rule: {'top_condition': {}, 'quota_vectors': {}} for rule in ('balanced', 'raw_failure', 'paired_risk')}
    same_allocation = 0
    shifted_rows = [row for row in payload['records']
                    if row['condition_id'] in ['home'] + sorted(candidate_conditions)]
    for _ in range(replicates):
        chosen = set().union(*(partitions[rng.randrange(blocks)] for _ in range(blocks)))
        sampled = {'schema': payload['schema'], 'models': payload['models'], 'conditions': payload['conditions'],
                   'records': [row for row in shifted_rows if row['reset_seed'] in chosen]}
        proposals = rank_allocations(sampled, candidate_conditions, budget, max_per_cell,
                                     min_anchor_success, aggregation)
        for rule in tally:
            quotas = proposals[rule]['quotas']
            top = max(sorted(quotas), key=lambda name: quotas[name])
            tally[rule]['top_condition'][top] = tally[rule]['top_condition'].get(top, 0) + 1
            vector = json.dumps(quotas, sort_keys=True)
            tally[rule]['quota_vectors'][vector] = tally[rule]['quota_vectors'].get(vector, 0) + 1
        if proposals['paired_risk']['quotas'] == proposals['raw_failure']['quotas']:
            same_allocation += 1
    return {'schema': 'post-n9-rank-stability-v1', 'research_track': 'L1', 'blocks': blocks,
            'block_size': size, 'replicates': replicates, 'resample_seed': RESAMPLE_SEED,
            'paired_equals_raw_allocations': same_allocation,
            'paired_equals_raw_frequency': same_allocation / replicates,
            'rules': {rule: {'top_condition_frequency': tally[rule]['top_condition'],
                             'distinct_quota_vectors': tally[rule]['quota_vectors'].__len__(),
                             'quota_vector_frequency': tally[rule]['quota_vectors']} for rule in tally},
            'limits': 'Block bootstrap over ten blocks is an uncertainty heuristic, not calibrated inference; '
                      'shared batch randomness and one realization per cell are not resolved by resampling.'}


def allocation_coincidence(payload, candidate_conditions, budget, max_per_cell, min_anchor_success=5):
    """Do the rules actually choose different demonstration quotas at the registered budget?"""
    proposals = rank_allocations(payload, candidate_conditions, budget, max_per_cell, min_anchor_success)
    vectors = {rule: proposals[rule]['quotas'] for rule in ('balanced', 'raw_failure', 'paired_risk')}
    distinct = len({json.dumps(v, sort_keys=True) for v in vectors.values()})
    return {'schema': 'post-n9-allocation-coincidence-v1', 'research_track': 'L1',
            'quota_vectors': vectors, 'distinct_allocations': distinct,
            'paired_equals_raw': vectors['paired_risk'] == vectors['raw_failure'],
            'degenerate': distinct == 1,
            'reading': 'If paired and raw coincide, the paired component adds no distinct selection at this '
                       'budget: choose the simpler baseline and do not launch a nominally different arm.'}


def trace_sample(payload, run, table=None, per_class=2):
    """Deterministic smallest-reset sample per transition class for the registered review conditions."""
    n9 = n9_module()
    run = n9.formal_run(n9.inside(ROOT, Path(run)))
    by_key = {}
    for row in payload['records']:
        if row['condition_id'] in TRACE_CONDITIONS:
            by_key.setdefault((row['model_id'], row['condition_id']), {})[row['reset_seed']] = row
    if table is None:
        table = transition_table(payload)
    sample, empty = [], []
    for model in payload['models']:
        home = {row['reset_seed']: row for row in payload['records']
                if row['model_id'] == model and row['condition_id'] == 'home'}
        for reset in sorted(home)[:per_class]:
            sample.append(_trace_row(run, model, 'home', reset, home[reset], 'home_reference'))
        for condition in TRACE_CONDITIONS:
            if condition == 'home':
                continue
            outcomes = by_key.get((model, condition), {})
            class_map = {klass: [] for klass in CLASSES}
            for reset, row in sorted(outcomes.items()):
                anchor = home.get(reset)
                if anchor is None or not anchor['valid']:
                    continue
                if anchor['success'] and row['success']:
                    class_map['retained_success'].append(reset)
                elif anchor['success'] and not row['success']:
                    class_map['loss'].append(reset)
                elif not anchor['success'] and row['success']:
                    class_map['gain'].append(reset)
                else:
                    class_map['both_fail'].append(reset)
            for klass in CLASSES:
                resets = class_map[klass][:per_class]
                if not resets:
                    empty.append(f'{model}/{condition}/{klass}: empty')
                for reset in resets:
                    sample.append(_trace_row(run, model, condition, reset, outcomes[reset], klass))
    return {'schema': 'post-n9-trace-sample-v1', 'research_track': 'L1', 'conditions': list(TRACE_CONDITIONS),
            'per_class_limit': per_class, 'sample': sample, 'empty_classes': empty,
            'observable_fields': list(METRIC_FIELDS),
            'unobservable': 'First contact and approach are not labelled in N9 records: they are unknown here, '
                            'not inferred from distance. Open the listed trace npz files for manual review.'}


def _trace_row(run, model, condition, reset, outcome, klass):
    row = {'model_id': model, 'condition_id': condition, 'class': klass, 'reset_seed': reset,
           'success': outcome['success'], 'valid': outcome['valid']}
    row.update({field: outcome.get(field) for field in METRIC_FIELDS})
    row['trace'] = str((run / outcome['trace']).relative_to(ROOT)) if outcome.get('trace') else None
    return row


def training_support_summary(run):
    """Cite the already-verified training-support audit; no unrestricted re-audit is performed here."""
    n9 = n9_module()
    run = n9.formal_run(n9.inside(ROOT, Path(run)))
    audit = read_json(run / 'TRAINING_SUPPORT_AUDIT.json')
    scalars = {k: v for k, v in audit.items() if isinstance(v, (str, int, float, list)) and k != 'schema'}
    return {'schema': 'post-n9-training-support-citation-v1', 'research_track': 'L1',
            'source': str((run / 'TRAINING_SUPPORT_AUDIT.json').relative_to(ROOT)),
            'recorded_fields': scalars,
            'scope': 'Already verified by N9 support audits; unresolved expert/filter and observation/action '
                     'contract fields remain the only open inspection targets.'}


def run_audit(run, config_path, final_dir, candidate_conditions, budget, max_per_cell,
              replicates=2000, min_anchor_success=5):
    payload = import_formal_run(run, config_path, final_dir)
    table = transition_table(payload)
    stability = block_resample(payload, candidate_conditions, budget, max_per_cell,
                               min_anchor_success, replicates=replicates)
    coincidence = allocation_coincidence(payload, candidate_conditions, budget, max_per_cell, min_anchor_success)
    traces = trace_sample(payload, run, table)
    support = training_support_summary(run)
    return payload, table, stability, coincidence, traces, support
