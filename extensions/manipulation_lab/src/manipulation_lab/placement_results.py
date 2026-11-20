"""P02 complete-task paired contrasts, explicitly separating analytical assistance."""
from .storage import inside, read_json, digest, file_hash, write_json, atomic_write
from .evaluation import eval_report
from .runner import report
from .cubeplace_statistics import summarize
from .cubeplace_results import verify_initial_trace


def _unit_evidence(plan, u, models, seeds, recipes, states):
    """Verify one recorded run's identity and return its episode rows.

    Reference units go through the same checks as freshly executed ones, so a reused arm only
    counts while its task, environment, checkpoint and feedback contract still match the plan.
    """
    run = inside(u['run'])
    m = read_json(run / 'manifest.json')
    ident = m['identity']
    if m['seeds'] != seeds or ident['spec'] != plan['task_spec'] or ident['files']['src/manipulation_lab/env.py'] != plan['environment_sha256'] or ident.get('initial_recipes_sha256') != digest(recipes):
        raise ValueError('task/initial/environment identity changed')
    if u['kind'] == 'expert':
        r = report(run)
        if r['complete'] != len(seeds):
            raise ValueError('expert window incomplete')
        rows = r['episodes']
    else:
        model = models[u['model']]
        if not eval_report(run)['complete']:
            raise ValueError('student window incomplete')
        if (ident.get('execution_action_steps') != 4 or ident.get('checkpoint_training_action_steps') != 4
                or ident['checkpoint_sha256'] != model['checkpoint_sha256']
                or ident['checkpoint_receipt_sha256'] != model['checkpoint_receipt_sha256']
                or ident['checkpoint_path'] != str(inside(model['checkpoint'])) or ident['train_step'] != 10000
                or ident.get('placement_feedback') != u['feedback'] or ident['max_seconds'] != u['active_cap_seconds']
                or ident.get('disk_floor_bytes') != plan['disk_floor_bytes']
                or ident['conditions'] != [{'id': 'home', 'kind': 'home', 'delta': [0., 0.]}]):
            raise ValueError('model/intervention identity changed')
        expected = [{'index': i, 'seed': seed, 'condition': ident['conditions'][0]} for i, seed in enumerate(seeds)]
        if m['jobs'] != expected:
            raise ValueError('home schedule changed')
        rows = [read_json(run / 'episodes' / f'{i:03d}' / 'episode.json') for i in range(len(seeds))]
    for r in rows:
        initial = r['initial_state']
        recipe = next(x for x in recipes if x['seed'] == r['seed'])
        if initial['recipe_sha256'] != digest(recipe) or digest(initial['state']) != initial['settled_state_sha256']:
            raise ValueError('settled receipt changed')
        if r['seed'] in states and states[r['seed']] != initial['settled_state_sha256']:
            raise ValueError('physical initial states not matched across units')
        states[r['seed']] = initial['settled_state_sha256']
        verify_initial_trace(run / 'episodes' / f"{r['index']:03d}" / 'trace.npz', initial)
    return rows


def analyze(plan):
    recipes = plan['initial_states']
    seeds = [r['seed'] for r in recipes]
    models = {f"{m['arm']}_{m['seed']}": m for m in plan['models']}
    cells, rates, states = {}, {}, {}
    expert_eligible = []
    for u in [*plan['units'], *plan.get('reference_units', [])]:
        rows = _unit_evidence(plan, u, models, seeds, recipes, states)
        if u['kind'] == 'expert':
            expert_eligible = [x for x in rows if x['termination'] != 'technical_failure']
            continue
        cells[u['id']] = rows
        eligible = [r for r in rows if r['termination'] != 'technical_failure']
        rates[u['id']] = {'successes': sum(r['success'] for r in eligible), 'eligible': len(eligible), 'planned': len(seeds),
            'technical_missing': len(seeds) - len(eligible), 'overridden_actions': sum(r['feedback_overrides'] for r in eligible),
            'episodes_with_override': sum(r['feedback_overrides'] > 0 for r in eligible),
            'reused_from_closed_operation': bool(u.get('read_only'))}
    comparisons = {}
    pairs = plan.get('comparisons') or [[family, control, treatment] for family in ('A', 'B')
                                         for control, treatment in (('baseline', 'hold'), ('baseline', 'align'), ('hold', 'align'))]
    for family, control, treatment in pairs:
        rows = []
        for model in plan['models']:
            if model['arm'] != family:
                continue
            key = f"{family}_{model['seed']}"
            for mode, label in ((control, 'A'), (treatment, 'B')):
                for r in cells[f'{key}_{mode}']:
                    rows.append({'initial_id': r['seed'], 'optimizer_seed': model['seed'], 'arm': label,
                        'status': 'technical_missing' if r['termination'] == 'technical_failure' else 'eligible', 'success': bool(r['success'])})
        c = summarize(rows, seeds, bootstrap_seed=plan['bootstrap_seed'])
        c['labels'] = {'control': control, 'treatment': treatment, 'direction': f'{treatment} minus {control}'}
        comparisons[f'{family}_{treatment}_vs_{control}'] = c
    ablation = plan['schema'] == 'cubeplace-ablation-plan-v1'
    complete = all(r['eligible'] == len(seeds) for r in rates.values())
    gate = plan['development_signal']
    if ablation:
        expert_successes, expert_eligible_count = _reused_expert(plan)
        complete = complete and expert_eligible_count == len(seeds)
        attribution, attribution_details = _attribution(plan, comparisons, complete)
        signal = attribution in ('XY_DOMINANT', 'HEIGHT_DOMINANT', 'BOTH_PARTIAL')
    else:
        expert_successes, expert_eligible_count = sum(r['success'] for r in expert_eligible), len(expert_eligible)
        complete = complete and expert_eligible_count == len(seeds)
        primary, causal = comparisons['B_align_vs_baseline'], comparisons['B_align_vs_hold']
        signal = bool(complete and expert_successes >= gate['expert_min_successes']
            and primary['equal_seed_mean_difference_pp'] >= gate['align_vs_baseline_min_pp']
            and causal['equal_seed_mean_difference_pp'] >= gate['align_vs_hold_min_pp']
            and all(r['difference_pp'] >= 0 for r in primary['per_seed'].values()))
        attribution, attribution_details = None, None
    return {'protocol': plan['protocol'], 'rates': rates, 'comparisons': comparisons, 'complete': complete,
        'expert_successes': expert_successes, 'expert_eligible': expert_eligible_count,
        'development_signal': signal, 'attribution': attribution, 'attribution_details': attribution_details,
        'automatic_additional_budget': False,
        'interpretation': ('Single-factor attribution of a bounded analytical assist on reused paired states; '
                           'not learned-policy improvement or independent confirmation.' if ablation else
                           'Bounded student-plus-analytical-assistance diagnostic, not learned-policy improvement or independent confirmation.')}


def _reused_expert(plan):
    """Take expert qualification from the closed source operation instead of re-running it."""
    reuse = plan['expert_reuse']
    operation = inside(reuse['source_operation'])
    if file_hash(operation / 'results/RESULTS_MANIFEST.json') != plan['closed_P02_results_manifest_sha256']:
        raise ValueError('reused expert evidence changed')
    result = read_json(operation / 'results/RESULTS.json')
    if (result['expert_successes'] != reuse['successes'] or result['expert_eligible'] != reuse['eligible']
            or not result['complete'] or result['expert_successes'] < plan['development_signal'].get('expert_min_successes', 0)):
        raise ValueError('reused expert window is not the qualified one')
    return result['expert_successes'], result['expert_eligible']


def _attribution(plan, comparisons, complete):
    """Fixed-before-launch decision table separating planar aiming from height holding."""
    gate = plan['development_signal']
    xy = comparisons['B_xy_only_vs_hold']['equal_seed_mean_difference_pp']
    height = comparisons['B_height_only_vs_hold']['equal_seed_mean_difference_pp']
    details = {'xy_only_minus_hold_pp': xy, 'height_only_minus_hold_pp': height,
        'xy_nonnegative_every_B_seed': all(r['difference_pp'] >= 0 for r in comparisons['B_xy_only_vs_hold']['per_seed'].values()),
        'height_nonnegative_every_B_seed': all(r['difference_pp'] >= 0 for r in comparisons['B_height_only_vs_hold']['per_seed'].values()),
        'combined_align_minus_hold_pp': comparisons.get('B_align_vs_hold', {}).get('equal_seed_mean_difference_pp')}
    if not complete:
        return 'INDETERMINATE', details
    if xy >= gate['xy_vs_hold_min_pp'] and height <= gate['height_vs_hold_max_pp']:
        return 'XY_DOMINANT', details
    if height >= gate['height_vs_hold_min_pp'] and xy <= gate['xy_vs_hold_max_pp']:
        return 'HEIGHT_DOMINANT', details
    if xy >= gate['both_partial_min_pp'] and height >= gate['both_partial_min_pp']:
        return 'BOTH_PARTIAL', details
    return 'INTERACTION_ONLY', details


def write_results(output, plan, result):
    import csv, io, uuid
    import numpy as np
    from .cubeplace_behavior import aggregate_run
    output = inside(output)
    if output.exists():
        receipt = read_json(output / 'RESULTS_MANIFEST.json')
        if receipt['plan_sha256'] != digest(plan) or read_json(output / 'RESULTS.json') != result:
            raise ValueError('Committed P02 result changed')
        for name, sha in receipt['files'].items():
            if file_hash(output / name) != sha:
                raise ValueError('Committed P02 artifact changed')
        return receipt
    staging = output.parent / ('.pending-results-' + uuid.uuid4().hex[:8])
    staging.mkdir(parents=True)
    behavior, rows, cases = {}, [], {}
    for u in [*plan['units'], *plan.get('reference_units', [])]:
        if u['kind'] == 'expert':
            continue
        run = inside(u['run'])
        b = aggregate_run(run)
        behavior[u['id']] = b
        selected = {}
        for e in b['episodes']:
            r = read_json(run / 'episodes' / f"{e['index']:03d}" / 'episode.json')
            rows.append({'unit': u['id'], 'seed': r['seed'], 'success': r['success'], 'lift': e['effective_lift'],
                'release': e['released_after_lift'], 'release_distances_mm': ';'.join(str(x) for x in e['release_distances_mm']),
                'overrides': r['feedback_overrides'], 'actions': r['steps'], 'clipped_actions': r['clipped_actions'],
                'queries': r['inference']['chunk_queries'], 'select_action_seconds': r['inference']['select_action_seconds'],
                'trace': e['trace_path'], 'trace_sha256': r['trace_sha256'], 'reused': bool(u.get('read_only'))})
            category = 'success' if e['complete_success'] else 'lifted_incomplete' if e['effective_lift'] else 'no_lift'
            selected.setdefault(category, {k: e[k] for k in ('index', 'seed', 'trace_path', 'trace_sha256')})
        cases[u['id']] = selected
    write_json(staging / 'RESULTS.json', result)
    write_json(staging / 'BEHAVIOR.json', behavior)
    write_json(staging / 'REPRESENTATIVE_CASES.json', {'selection': 'first eligible index per category, never best-case', 'cases': cases})
    stream = io.StringIO(newline='')
    fieldnames = ['unit', 'seed', 'success', 'lift', 'release', 'release_distances_mm', 'overrides', 'actions',
                  'clipped_actions', 'queries', 'select_action_seconds', 'trace', 'trace_sha256']
    if plan.get('reference_units'):
        fieldnames.append('reused')
    writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader(); writer.writerows(rows)
    atomic_write(staging / 'EPISODES.csv', stream.getvalue().encode())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    modes = plan.get('chart_modes') or ['baseline', 'hold', 'align']
    palette = ['#657d91', '#b6a16e', '#cf7842', '#5c8f6a', '#8a6fa3']
    columns = 2
    rows_of_axes = -(-len(plan['models']) // columns)
    fig, axes = plt.subplots(rows_of_axes, columns, figsize=(11, 3.5 * rows_of_axes), sharey=True)
    fields = ('recorded_double_contact', 'effective_lift', 'near_goal_after_lift', 'released_after_lift', 'complete_success')
    width = .8 / len(modes)
    for ax, m in zip(np.atleast_1d(axes).flat, plan['models']):
        key = f"{m['arm']}_{m['seed']}"
        for index, mode in enumerate(modes):
            b = behavior[f'{key}_{mode}']
            ax.bar(np.arange(5) + (index - (len(modes) - 1) / 2) * width, [b['stage_counts'][f] for f in fields],
                   width, label=mode, color=palette[index % len(palette)])
        ax.set_xticks(range(5), ['Contact', 'Lift', 'Near goal', 'Release', 'Complete'])
        ax.set_ylim(0, len(plan['initial_states'])); ax.set_title(key); ax.legend(); ax.set_ylabel('Episodes')
    for ax in np.atleast_1d(axes).flat[len(plan['models']):]:
        ax.axis('off')
    fig.suptitle(plan['title'] + ': fixed student and bounded analytical placement assistance')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(staging / ('BEHAVIOR_STAGES.' + suffix), dpi=160)
    plt.close(fig)
    ablation = plan['schema'] == 'cubeplace-ablation-plan-v1'
    lines = [('# P03 placement single-factor ablation' if ablation else '# P02 placement assistance diagnostic'), '',
        ('P02 is complete and its combined correction passed the registered development gate. Only the two new single-factor '
         'conditions run here; baseline/hold/align rows are read from the closed P02 operation and marked as reused.'
         if ablation else 'H01 is closed and CP4 was not entered. All conditions retain H4 and the same fixed weights.'),
        'The assisted conditions are analytically assisted policies, not students that learned a new skill.', '',
        '| Fixed model / condition | Complete successes / eligible | Override episodes | Technical missing | Reused |', '|---|---:|---:|---:|---|']
    for key, r in result['rates'].items():
        lines.append(f'| {key} | {r["successes"]}/{r["eligible"]} | {r["episodes_with_override"]} | {r["technical_missing"]} '
                     f'| {"closed P02" if r["reused_from_closed_operation"] else "this run"} |')
    for name, c in result['comparisons'].items():
        lines += ['', '## ' + name, '', f'Equal-seed paired difference: {c["equal_seed_mean_difference_pp"]} pp; initial-state group bootstrap interval: {c["group_bootstrap_interval_pp"]}.',
                  'This interval applies to these fixed models, not an optimizer population.']
        for seed, r in c['per_seed'].items():
            lines.append(f'- Seed {seed}: {r["difference_pp"]} pp on {r["paired_n"]} paired states.')
    lines += ['', '## Decision', '', f'Expert: {result["expert_successes"]}/{result["expert_eligible"]}; complete window: {result["complete"]}; registered diagnostic signal: {result["development_signal"]}.'
        + (f' Registered attribution: **{result["attribution"]}** ({result["attribution_details"]}).' if ablation else ''),
        ('XY_DOMINANT means planar aiming carries the combined gain and height holding adds nothing. HEIGHT_DOMINANT is the '
         'reverse. BOTH_PARTIAL means each factor alone helps but neither reaches the combined effect. INTERACTION_ONLY means '
         'the gain needs both together, which closes this bounded analytical controller rather than expanding it. '
         'In every case the residual break stays where the offline release segmentation put it: the student does not complete '
         'retreat and settle after release.' if ablation else
         'If alignment exceeds both baseline and hold, terminal translation contributes beyond release delay. If only hold helps, study release eligibility supervision. If neither helps, close this bounded controller and inspect object-relative placement or earlier grasp failure.'),
        'A gain is assistance evidence and may motivate a separately planned learned intervention. It is not learned-policy success, novelty or independent confirmation. No extra budget is triggered. No-gain, seed-limited, missing or no-trigger outcomes must be retained.',
        'Success remains the full original physical task at 18 mm. The 10 mm controller radius is an intervention parameter, not a changed success criterion.',
        'The episode table reports overrides, queries and inference cost; trigger eligibility comes only from executed commands and joints, not object/contact truth.']
    atomic_write(staging / 'REPORT.md', ('\n'.join(lines)+'\n').encode())
    receipt = {'protocol': plan['protocol'], 'plan_sha256': digest(plan), 'files': {p.name: file_hash(p) for p in sorted(staging.iterdir())}}
    write_json(staging / 'RESULTS_MANIFEST.json', receipt)
    staging.rename(output)
    return receipt
