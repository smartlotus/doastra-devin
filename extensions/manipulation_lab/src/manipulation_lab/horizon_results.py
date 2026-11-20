"""Paired frozen-model execution-horizon results; no training or new comparisons."""
from .cubeplace_statistics import summarize
from .cubeplace_results import verify_initial_trace
from .evaluation import eval_report
from .runner import report
from .storage import ROOT, inside, read_json, digest, file_hash


def analyze(plan):
    recipes = plan['initial_states']
    seeds = [r['seed'] for r in recipes]
    models = {f"{m['arm']}_{m['seed']}": m for m in plan['models']}
    rows_by_arm = {'A': [], 'B': []}
    rates = {}
    settled = {}
    for unit in plan['units']:
        run = inside(unit['run'])
        if unit['kind'] == 'expert':
            expert_manifest = read_json(run / 'manifest.json')
            expert = report(run)
            ei = expert_manifest['identity']
            if (expert['complete'] != len(seeds) or expert_manifest['seeds'] != seeds
                    or ei['spec'] != plan['task_spec'] or ei.get('reset_profile', 'default') != 'default'
                    or ei['files']['src/manipulation_lab/env.py'] != plan['environment_sha256']
                    or ei.get('initial_recipes_sha256') != digest(recipes)):
                raise ValueError('Incomplete or mismatched expert window')
            for r in expert['episodes']:
                initial = r['initial_state']
                recipe = next(x for x in recipes if x['seed'] == r['seed'])
                if initial['recipe_sha256'] != digest(recipe) or digest(initial['state']) != initial['settled_state_sha256']:
                    raise ValueError('Expert initial receipt changed')
                settled[r['seed']] = initial['settled_state_sha256']
                verify_initial_trace(run / 'episodes' / f"{r['index']:03d}" / 'trace.npz', initial)
            continue
        model = models[unit['model']]
        manifest = read_json(run / 'manifest.json')
        ident = manifest['identity']
        checked = eval_report(run)
        if not checked['complete'] or manifest['seeds'] != seeds:
            raise ValueError('All horizon cells need the complete paired window')
        if (ident.get('execution_action_steps') != unit['execution_steps'] or ident.get('checkpoint_training_action_steps') != 4
                or ident['checkpoint_sha256'] != model['checkpoint_sha256']
                or ident['checkpoint_path'] != str(inside(model['checkpoint']))
                or ident['checkpoint_receipt_sha256'] != model['checkpoint_receipt_sha256']
                or ident['train_step'] != 10000 or ident['disk_floor_bytes'] != plan['disk_floor_bytes']
                or ident['max_seconds'] != unit['active_cap_seconds']
                or ident['conditions'] != [{'id': 'home', 'kind': 'home', 'delta': [0., 0.]}]
                or ident['initial_recipes_sha256'] != digest(recipes)
                or ident['spec'] != plan['task_spec'] or ident['files']['src/manipulation_lab/env.py'] != plan['environment_sha256']):
            raise ValueError('Horizon intervention or non-intervention identity changed')
        if manifest['jobs'] != [{'index': i, 'seed': s, 'condition': ident['conditions'][0]} for i, s in enumerate(seeds)]:
            raise ValueError('Horizon home jobs differ from the registered schedule')
        count = eligible = 0
        for job in manifest['jobs']:
            p = run / 'episodes' / f"{job['index']:03d}"
            r = read_json(p / 'episode.json')
            initial = r['initial_state']
            recipe = next(x for x in recipes if x['seed'] == r['seed'])
            if initial['recipe_sha256'] != digest(recipe) or digest(initial['state']) != initial['settled_state_sha256']:
                raise ValueError('Initial receipt changed')
            if settled.get(r['seed']) != initial['settled_state_sha256']:
                raise ValueError('Expert and all eight student conditions need identical physical initial states')
            verify_initial_trace(p / 'trace.npz', initial)
            valid = r['termination'] != 'technical_failure'
            eligible += int(valid)
            count += int(valid and r['success'])
            rows_by_arm[model['arm']].append({'initial_id': r['seed'], 'optimizer_seed': model['seed'],
                'arm': 'A' if unit['execution_steps'] == 4 else 'B',
                'status': 'technical_missing' if r['termination'] == 'technical_failure' else 'eligible', 'success': bool(r['success'])})
        rates[unit['id']] = {'successes': count, 'eligible': eligible, 'planned': len(seeds), 'technical_missing': len(seeds) - eligible}
    comparisons = {arm: summarize(rows, seeds, bootstrap_seed=plan['bootstrap_seed']) for arm, rows in rows_by_arm.items()}
    primary = comparisons['B']
    full = all(c['eligible'] == len(seeds) for x in comparisons.values() for c in x['counts'].values())
    expert_eligible = [r for r in expert['episodes'] if r['termination'] != 'technical_failure']
    expert_successes = sum(r['success'] for r in expert_eligible)
    gate = plan['development_signal']
    signal = bool(full and len(expert_eligible) == len(seeds) and primary['equal_seed_mean_difference_pp'] >= gate['mean_gain_min_pp']
                  and all(x['difference_pp'] >= 0 for x in primary['per_seed'].values()) and expert_successes >= gate['expert_min_successes'])
    return {'protocol': plan['protocol'], 'comparison_labels': {'A': 'execute 4 steps', 'B': 'execute 1 step'},
            'primary_control_memory': primary, 'secondary_zero_channels': comparisons['A'], 'rates': rates,
            'expert_successes': expert_successes, 'expert_eligible': len(expert_eligible), 'complete': full, 'development_signal': signal,
            'automatic_additional_budget': False,
            'interpretation': 'Execution-horizon information/feedback diagnostic on four fixed models; not a new training recipe or independent method confirmation.'}


def write_results(output, plan, result):
    """Commit an English report, raw-derived behavior/cost table and figure as one directory."""
    import csv
    import io
    import uuid
    import numpy as np
    from .storage import atomic_write, write_json
    from .cubeplace_behavior import aggregate_run
    output = inside(output)
    if output.exists():
        receipt = read_json(output / 'RESULTS_MANIFEST.json')
        if receipt['plan_sha256'] != digest(plan) or read_json(output / 'RESULTS.json') != result:
            raise ValueError('Committed H01 results differ from current raw evidence')
        for name, sha in receipt['files'].items():
            if file_hash(output / name) != sha:
                raise ValueError('Committed H01 result artifact changed: ' + name)
        return receipt
    staging = output.parent / ('.pending-results-' + uuid.uuid4().hex[:8])
    staging.mkdir(parents=True)
    behavior, rows, costs = {}, [], {}
    for unit in plan['units']:
        if unit['kind'] != 'evaluation':
            continue
        run = inside(unit['run'])
        b = aggregate_run(run)
        behavior[unit['id']] = b
        queries = seconds = actions = clipped = 0
        for episode in b['episodes']:
            r = read_json(run / 'episodes' / f"{episode['index']:03d}" / 'episode.json')
            cost = r['inference']
            queries += cost['chunk_queries']
            seconds += cost['select_action_seconds']
            actions += r['steps']
            clipped += r['clipped_actions']
            rows.append({'unit': unit['id'], 'seed': r['seed'], 'success': r['success'],
                'lift': episode['effective_lift'], 'near_goal': episode['near_goal_after_lift'],
                'release': episode['released_after_lift'],
                'release_distances_mm': ';'.join(f'{v:.6f}' for v in episode['release_distances_mm']),
                'actions': r['steps'], 'clipped_actions': r['clipped_actions'],
                'chunk_queries': cost['chunk_queries'], 'select_action_seconds': cost['select_action_seconds'],
                'trace_sha256': r['trace_sha256'], 'trace_path': episode['trace_path']})
        costs[unit['id']] = {'eligible_episodes': b['eligible'], 'actions': actions, 'clipped_actions': clipped,
            'chunk_queries': queries, 'select_action_seconds': seconds,
            'seconds_per_query_including_queue_overhead': seconds / queries if queries else None}
    write_json(staging / 'RESULTS.json', result)
    write_json(staging / 'BEHAVIOR.json', behavior)
    write_json(staging / 'INFERENCE_COST.json', {'timing_scope': 'select_action through CPU materialization, excludes preparation/physics; only eligible episodes', 'units': costs})
    stream = io.StringIO(newline='')
    fields = list(rows[0]) if rows else ['unit', 'seed', 'success']
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(staging / 'EPISODES.csv', stream.getvalue().encode())
    cases = {}
    for unit, b in behavior.items():
        selected = {}
        for r in b['episodes']:
            category = 'success' if r['complete_success'] else 'lifted_incomplete' if r['effective_lift'] else 'no_lift'
            selected.setdefault(category, {k: r[k] for k in ('index', 'seed', 'trace_path', 'trace_sha256')})
        cases[unit] = selected
    write_json(staging / 'REPRESENTATIVE_CASES.json', {'selection': 'first eligible index per observed category; no best-case selection', 'cases': cases})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields = ('recorded_double_contact', 'effective_lift', 'near_goal_after_lift', 'released_after_lift', 'complete_success')
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for ax, m in zip(axes.flat, plan['models']):
        key = f"{m['arm']}_{m['seed']}"
        for h, offset, color in ((4, -.18, '#657d91'), (1, .18, '#cf7842')):
            b = behavior[f'{key}_H{h}']
            ax.bar(np.arange(5) + offset, [b['stage_counts'][f] for f in fields], .36, label=f'H{h} (n={b["eligible"]})', color=color)
        ax.set_title(key)
        ax.set_xticks(range(5), ['Contact', 'Lift', 'Near goal', 'Release', 'Complete'])
        ax.set_ylim(0, 20)
        ax.set_ylabel('Episodes')
        ax.legend()
    fig.suptitle('Fixed-model execution feedback diagnostic')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):
        fig.savefig(staging / ('BEHAVIOR_STAGES.' + suffix), dpi=160)
    plt.close(fig)
    lines = ['# Fixed-model execution feedback diagnostic', '',
        'The preceding control-memory version is closed. CP4 was not entered. This is a separate inference-only diagnostic.', '',
        '| Fixed model | Horizon | Complete successes / eligible | Technical missing |', '|---|---:|---:|---:|']
    for unit, r in result['rates'].items():
        lines.append(f'| {unit.rsplit("_H", 1)[0]} | {unit.rsplit("_H", 1)[1]} | {r["successes"]}/{r["eligible"]} | {r["technical_missing"]} |')
    for label, key in [('Primary: control-memory models', 'primary_control_memory'), ('Secondary: zero-channel models', 'secondary_zero_channels')]:
        c = result[key]
        lines += ['', '## ' + label, '',
            f'Equal-seed mean paired H1 minus H4 difference: {c["equal_seed_mean_difference_pp"]} percentage points.',
            f'Initial-state group bootstrap interval: {c["group_bootstrap_interval_pp"]}.',
            'The interval concerns these fixed models; it does not estimate optimizer-population uncertainty.']
        for seed, r in c['per_seed'].items():
            lines += [f'- Seed {seed}: {r["difference_pp"]} pp, {r["paired_n"]} matched outcomes; H1-only {r["B_only"]}, H4-only {r["A_only"]}.']
    signal = result['development_signal']
    lines += ['', '## Interpretation and next decision', '',
        f'Expert reference: {result["expert_successes"]}/{result["expert_eligible"]} eligible episodes. Complete paired student window: {result["complete"]}.',
        f'Registered diagnostic signal: {"PRESENT" if signal else "NOT PRESENT"}.',
        'A consistent positive contrast would support execution frequency as a contributor to failure. It would not prove that queued release commands alone caused failure: query frequency also changes subsequent observations and action sequences.',
        'A seed-specific contrast indicates an interaction with learned behavior. With no consistent gain, this execution-only intervention should close; the next candidate must address the recorded grasp or placement failure and requires a separate plan.',
        'No additional budget or confirmation is triggered automatically. Any subsequent experiment requires a new user launch instruction.', '',
        'Behavior stages, all eligible episode rows, deterministic case references and inference cost are in the adjacent artifacts. Success remains the original full physical task at 18 mm; partial behaviors do not count as complete success.']
    atomic_write(staging / 'REPORT.md', ('\n'.join(lines) + '\n').encode())
    receipt = {'protocol': plan['protocol'], 'plan_sha256': digest(plan),
               'files': {p.name: file_hash(p) for p in sorted(staging.iterdir())}}
    write_json(staging / 'RESULTS_MANIFEST.json', receipt)
    staging.rename(output)
    return receipt
