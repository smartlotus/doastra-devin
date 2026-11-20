"""P1 bounded repeat-home diagnostic: repeat-aware identity, streams, budget and contracts.

Preparation for the 480-episode repeat-home diagnostic defined in plans/20260927_post_n9. The
frozen N9 evaluator pins repeat to zero and one inference stream per reset, so repeats need their
own job identity. This module derives it without touching frozen code: jobs keep the N9 stable-key
shape but bind a different protocol salt, an explicit repeat and inference seeds drawn from a
registered stage/model/repeat/reset rule. Nothing here starts a rollout.
"""
from __future__ import annotations

from pathlib import Path

from .contracts import ROOT, digest, read_json

SCHEMA = 'post-n9-repeat-diagnostic-v1'
STAGE_ID = 'post_n9_p1_repeat_home'
JOB_SALT = 'post-n9-repeat-home-v1'
INFERENCE_SEED_BASE = 2_000_000
INFERENCE_SEED_SPAN = 1_000_000


def n9_module():
    import sys
    for entry in (str(ROOT / 'src'), str(ROOT / 'scripts')):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import n9_spatial_eval as n9
    return n9


def validate_repeat_design(cfg):
    """Bind the diagnostic to the completed N9 evidence and refuse anything launch-shaped."""
    if cfg.get('schema') != SCHEMA or cfg.get('status') != 'DESIGN_ONLY_NOT_LAUNCHABLE':
        raise ValueError('only the nonlaunchable repeat-diagnostic draft schema is supported')
    if cfg.get('execution_enabled') is not False:
        raise ValueError('the draft never enables execution')
    n9 = n9_module()
    source = cfg['source_n9']
    n9_config = n9.validate(read_json(ROOT / source['config']))
    report = read_json(ROOT / source['final_report'])
    if report.get('mode') != 'final' or report.get('cells_pass') != n9_config['evaluation']['num_cells']:
        raise ValueError('the repeat diagnostic binds the completed N9 final package, nothing else')
    models = {model['id']: model for model in n9_config['models']}
    declared = cfg['models']
    if [m['id'] for m in declared] != sorted(models) or len(declared) != 6:
        raise ValueError('the diagnostic covers exactly the six frozen N9 checkpoints')
    for model in declared:
        original = models[model['id']]
        for key in ('policy', 'mode', 'checkpoint', 'batch'):
            if model[key] != original[key]:
                raise ValueError(f'checkpoint identity drift for {model["id"]}: {key}')
    condition = cfg['condition']
    if condition['id'] != 'home' or condition['kind'] != 'home' or condition['delta'] != [0., 0.]:
        raise ValueError('the repeat diagnostic is home-only by design')
    window = cfg['reset_window']
    n9_base, n9_count = n9_config['evaluation']['seed_base'], n9_config['evaluation']['count_per_cell']
    if window['n9_base'] != n9_base or window['n9_count'] != n9_count:
        raise ValueError('reset window must cite the N9 evaluation window')
    subset = cfg['reset_window']['subset_count']
    if type(subset) is not int or not 0 < subset < n9_count:
        raise ValueError('subset must be a strict prefix of the N9 window')
    repeats = cfg['repeats']
    if not repeats or len(repeats) != len(set(repeats)) or any(type(r) is not int or r < 1 for r in repeats):
        raise ValueError('repeats must be distinct positive integers; N9 itself is repeat zero')
    if cfg['max_steps'] != n9_config['evaluation']['max_steps'] or \
            cfg['success_predicate'] != n9_config['evaluation']['success_predicate']:
        raise ValueError('success contract must match the N9 evaluator contract')
    per_model = subset * len(repeats)
    estimate = sum(per_model * cfg['budget']['per_episode_seconds'][m['policy']] for m in declared) / 3600
    if abs(estimate - cfg['budget']['estimated_active_hours']) > 0.02 * estimate:
        raise ValueError('declared cost estimate does not follow from the per-episode anchors')
    cap = cfg['budget']['total_active_hours_cap']
    if type(cap) is not float and type(cap) is not int or cap <= estimate:
        raise ValueError('the hard cap must exceed the estimate and is never extended after launch')
    control = (ROOT / cfg['control_root']).resolve() if not Path(cfg['control_root']).is_absolute() else Path(cfg['control_root'])
    if not control.is_relative_to(ROOT / '.runtime'):
        raise ValueError('the diagnostic controls its own STOP under .runtime, never the project root')
    if cfg.get('run_prefix') != 'runs/l1_repeat_home_':
        raise ValueError('diagnostic runs live under runs/l1_repeat_home_*; N9 paths are never appended to')
    return cfg


def subset_resets(cfg):
    """The first N resets of the N9 window by index, fixed before any subset outcome is inspected."""
    window = cfg['reset_window']
    return list(range(window['n9_base'], window['n9_base'] + window['subset_count']))


def derive_inference_seed(model_id, repeat, reset):
    """Registered stream rule: a stable function of stage, model, repeat and reset identity."""
    value = int(digest([STAGE_ID, model_id, repeat, reset])[:8], 16)
    return INFERENCE_SEED_BASE + value % INFERENCE_SEED_SPAN


def inference_seed_rule():
    return (f'{STAGE_ID}: inference_seed = {INFERENCE_SEED_BASE} + '
            f'digest([stage, model_id, repeat, reset]) mod {INFERENCE_SEED_SPAN}; Diffusion keeps one '
            'shared stream per frozen batch at the minimum batch seed, ACT seeds each episode directly')


def checkpoint_digests(model, source_run=None):
    """Policy file digests with provenance.

    The frozen N9 checkpoints are inference-only: their training_state.pt is no longer on disk, so
    the full checkpoint verification cannot run. The policy bytes are hashed directly, checked
    against the checkpoint receipt where recorded, and bound to the completed N9 cell manifest for
    the same model when given. A missing weight is never substituted with a placeholder digest.
    """
    n9 = n9_module()
    checkpoint = n9.inside(ROOT, Path(model['checkpoint']))
    wanted = ('model.safetensors', 'policy_preprocessor.json', 'policy_postprocessor.json', 'config.json')
    try:
        return n9.processor_hashes(checkpoint), 'n9_verified_full_checkpoint'
    except (ValueError, FileNotFoundError, OSError):
        pass
    receipt_path = checkpoint / 'checkpoint.json'
    recorded = n9.read_json(receipt_path)['files'] if receipt_path.is_file() else {}
    digests = {}
    for name in wanted:
        path = checkpoint / name
        if not path.is_file():
            raise ValueError(f'checkpoint policy file missing: {name}')
        digests[name] = n9.file_hash(path)
        if recorded.get(name) not in (None, digests[name]):
            raise ValueError(f'checkpoint file changed against its receipt: {name}')
    if 'training_state.pt' not in recorded:
        raise ValueError('checkpoint receipt does not declare its training state')
    provenance = 'inference_only_checkpoint_policy_digests_bound_to_n9_manifest'
    if source_run:
        manifest = n9.read_json(n9.inside(ROOT, Path(source_run)) / f'eval9_{model["id"]}_home' / 'manifest.json')
        if manifest.get('processors') != digests:
            raise ValueError('policy digests disagree with the completed N9 cell manifest')
    else:
        provenance = 'inference_only_checkpoint_policy_digests_receipt_unbound'
    return digests, provenance


def repeat_jobs(cfg, model, repeat, processors=None, code=None):
    """One job per subset reset for one model and repeat, with N9-disjoint keys."""
    n9 = n9_module()
    if processors is None:
        processors, _ = checkpoint_digests(model, cfg['source_n9']['run'])
    if code is None:
        from spatial.runtime import code_fingerprint
        code = code_fingerprint()
    evaluator = n9.EVALUATOR_ACT if model['policy'] == 'act' else n9.EVALUATOR_DIFFUSION
    condition = cfg['condition']
    jobs = []
    for seed in subset_resets(cfg):
        inference_seed = derive_inference_seed(model['id'], repeat, seed)
        job = {'variant': model['mode'], 'condition': condition, 'seed': seed, 'repeat': repeat,
               'inference_seed': inference_seed,
               'checkpoint_hash': processors['model.safetensors'],
               'processor_hash': processors['policy_preprocessor.json'],
               'postprocessor_hash': processors['policy_postprocessor.json'],
               'protocol': SCHEMA, 'evaluator': evaluator, 'code_fingerprint': code,
               'max_steps': cfg['max_steps']}
        job['key'] = n9.stable_key(JOB_SALT, SCHEMA, evaluator, code, model['mode'],
                                   job['checkpoint_hash'], job['processor_hash'],
                                   job['postprocessor_hash'], condition['id'], condition['kind'],
                                   [float(v) for v in condition['delta']], seed, repeat,
                                   inference_seed, cfg['max_steps'])
        jobs.append(job)
    return jobs


def assert_no_n9_collision(cfg):
    """Repeat identity must change every key without reusing any original N9 home key."""
    n9 = n9_module()
    n9_config = n9.validate(read_json(ROOT / cfg['source_n9']['config']))
    identity = {'processors': {'model.safetensors': 'x', 'policy_preprocessor.json': 'y',
                               'policy_postprocessor.json': 'z'},
                'seed_base': n9_config['evaluation']['seed_base'],
                'count': n9_config['evaluation']['count_per_cell'],
                'code': 'x', 'max_steps': cfg['max_steps']}
    made = set()
    for model in cfg['models']:
        cell = {'id': f'eval9_{model["id"]}_home', 'model_id': model['id']}
        condition = {'id': 'home', 'kind': 'home', 'delta': [0., 0.]}
        frozen = n9.cell_identity(n9_config, cell, model, condition, identity)
        made |= {job['key'] for job in n9.cell_jobs(frozen, model['mode'])}
    repeat_made = set()
    for model in cfg['models']:
        for repeat in cfg['repeats']:
            repeat_made |= {job['key'] for job in repeat_jobs(cfg, model, repeat)}
    overlap = made & repeat_made
    if overlap:
        raise ValueError(f'repeat keys collide with N9 identities: {len(overlap)}')
    return {'n9_home_keys': len(made), 'repeat_keys': len(repeat_made), 'overlap': 0}


def batch_plans(cfg, processors=None, code=None):
    """Frozen batch tables over the subset jobs; Diffusion keeps its batch-of-ten slot grouping."""
    n9 = n9_module()
    plans = {}
    cached = {}
    for model in cfg['models']:
        if processors is None and model['id'] not in cached:
            cached[model['id']] = checkpoint_digests(model, cfg['source_n9']['run'])[0]
        model_processors = processors if processors is not None else cached[model['id']]
        for repeat in cfg['repeats']:
            jobs = repeat_jobs(cfg, model, repeat, model_processors, code)
            node = f'{model["id"]}_home_repeat{repeat:02d}'
            plans[node] = {'model_id': model['id'], 'repeat': repeat, 'jobs': jobs,
                           'batches': n9.batch_plan(jobs, model['batch'])}
    return plans


def cost_estimate(cfg):
    per_model = cfg['reset_window']['subset_count'] * len(cfg['repeats'])
    seconds = sum(per_model * cfg['budget']['per_episode_seconds'][model['policy']]
                  for model in cfg['models'])
    return {'episodes': per_model * len(cfg['models']), 'seconds': round(seconds, 2),
            'active_hours': round(seconds / 3600, 4),
            'note': 'Measured N9 home anchors; startup, checkpoint loading and verification add overhead '
                    'outside this estimate. The registered cap is never extended after launch.'}


def plan_identity(cfg):
    """The run-plan identity without touching the filesystem: the run path is derived from it."""
    validate_repeat_design(cfg)
    return digest({'schema': cfg['schema'], 'models': cfg['models'], 'condition': cfg['condition'],
                   'reset_window': cfg['reset_window'], 'repeats': cfg['repeats'],
                   'max_steps': cfg['max_steps'], 'success_predicate': cfg['success_predicate'],
                   'inference_seed_rule': inference_seed_rule(),
                   'source_n9': cfg['source_n9'], 'cost': cost_estimate(cfg)})


def prepare_run(cfg, out_path=None):
    """Emit the PREPARED_NOT_EXECUTED run plan: identities, jobs, batches, budget, outputs."""
    validate_repeat_design(cfg)
    collision = assert_no_n9_collision(cfg)
    plans = batch_plans(cfg)
    cells = {name: {'model_id': plan['model_id'], 'repeat': plan['repeat'], 'job_count': len(plan['jobs']),
                    'batch_count': len(plan['batches']), 'jobs': plan['jobs'], 'batches': plan['batches']}
             for name, plan in plans.items()}
    identity = plan_identity(cfg)
    run = ROOT / (cfg['run_prefix'] + identity[:12])
    run_label = run.relative_to(ROOT).as_posix()
    if run.exists():
        raise ValueError(f'prepared diagnostic destination already exists: {run}')
    plan = {'schema': 'post-n9-repeat-run-plan-v1', 'research_track': 'L1',
            'status': 'PREPARED_NOT_EXECUTED', 'execution_enabled': False,
            'identity': identity, 'identity_note': 'run path binds cfg identity; inputs are hashed by the '
            'CLI prepare-repeat output',
            'run': run_label, 'control_root': cfg['control_root'],
            'cells': cells, 'collision_check': collision,
            'inference_seed_rule': inference_seed_rule(),
            'budget': {**cfg['budget'], 'meter': 'wall-clock active seconds persisted in run state; '
                                               'the cap stops the campaign at a batch boundary'},
            'planned_outputs': cfg['outputs'],
            'conditions_before_execution': ['P0 audit receipt present', 'explicit diagnostic-launch instruction',
                                            'GPU admission with bounded wait', 'pause/resume adapter acceptance'],
            'limits': 'Preparation only: no rollout, no training, no claim about noise turnover.'}
    if out_path is not None:
        from .contracts import write_new
        write_new(out_path, plan)
    return plan


def pause_identity_contract(cfg, plan):
    """The adapter acceptance the runner must satisfy before P1 outcomes count.

    PAUSE_AND_IDENTITY_ACCEPTANCE.json is produced by a real pause/resume cycle of the bounded
    runner; this function only defines and locally checks its shape.
    """
    required = {'schema': 'post-n9-pause-identity-acceptance-v1', 'research_track': 'L1',
                'run': plan['run'], 'checks': {
                    'batch_membership_preserved': 'resume read batches.json and refused to regroup',
                    'completed_bytes_intact': 'committed episode keys and trace hashes reverified after resume',
                    'no_duplicate_keys': 'episode key set equals the planned job key set per cell',
                    'budget_meter_continuity': 'elapsed active seconds accumulated across the pause',
                    'control_scope': 'only the diagnostic control STOP was honoured; project and other '
                                     'stage scopes were left to their owners'},
                'verdict': 'PENDING_REAL_CYCLE'}
    if plan['status'] != 'PREPARED_NOT_EXECUTED':
        raise ValueError('the acceptance contract binds the prepared run plan')
    return required


def p1_stop_requested(control):
    """Scope-aware STOP check for the diagnostic: its own marker plus project-wide legacy scopes."""
    import json as _json
    path = Path(control) / 'STOP'
    if not path.exists():
        return False
    try:
        row = _json.loads(path.read_text(encoding='utf-8'))
    except (ValueError, OSError):
        return True
    return row.get('stage') in (None, '', STAGE_ID, 'p1', 'all', 'project')


def repeat_outcomes(run):
    """Per (model, repeat) valid home outcomes from a completed or partial diagnostic run."""
    n9 = n9_module()
    run = n9.inside(ROOT, Path(run))
    outcomes = {}
    for node_dir in sorted(run.glob('*_home_repeat*')):
        model_id, repeat = node_dir.name.rsplit('_home_repeat', 1)
        rows = {}
        for path in sorted((node_dir / 'episodes').glob('*.json')):
            row = n9.read_json(path)
            if row['valid']:
                if row['seed'] in rows and rows[row['seed']] != row['success']:
                    raise ValueError(f'duplicate episode key under two outcomes: {node_dir.name}/{row["seed"]}')
                rows[row['seed']] = row['success']
        outcomes[model_id, int(repeat)] = rows
    return outcomes


def original_outcomes(run, subset_resets):
    """N9 repeat-zero home outcomes on the shared subset, read from the completed formal run."""
    n9 = n9_module()
    run = n9.formal_run(n9.inside(ROOT, Path(run)))
    outcomes = {}
    for model_dir in sorted(run.glob('eval9_*_home')):
        model_id = model_dir.name[len('eval9_'):-len('_home')]
        rows = {}
        for path in sorted((model_dir / 'episodes').glob('*.json')):
            row = n9.read_json(path)
            if row['valid'] and row['seed'] in subset_resets:
                rows[row['seed']] = row['success']
        outcomes[model_id] = rows
    return outcomes


def repeat_analysis(run, n9_run, cfg):
    """Discordance ledger: original versus each repeat, repeats versus each other, and the
    N9 fixed spatial contrasts measured on exactly the same subset resets for comparison.

    No subtraction identifies a pure causal spatial effect; this is a descriptive diagnostic.
    """
    from .n9_diagnostics import import_formal_run, transition_table
    subset = set(subset_resets(cfg))
    n9 = n9_module()
    run = n9.inside(ROOT, Path(run))
    n9_run = n9.formal_run(n9.inside(ROOT, Path(n9_run)))
    repeated = repeat_outcomes(run)
    original = original_outcomes(n9_run, subset)
    models = sorted({model_id for model_id, _ in repeated} | set(original))
    pairs = []
    for model_id in models:
        arms = {**{'original': original.get(model_id, {})},
                **{f'repeat{repeat}': repeated[model_id, repeat]
                   for (mid, repeat) in sorted(repeated) if mid == model_id}}
        names = sorted(arms)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                left, right = arms[first], arms[second]
                both = sorted(left.keys() & right.keys())
                if not both:
                    continue
                only_left = sum(left[s] and not right[s] for s in both)
                only_right = sum(right[s] and not left[s] for s in both)
                agree = sum(left[s] == right[s] for s in both)
                pairs.append({'model_id': model_id, 'comparison': f'{first}_vs_{second}',
                              'jointly_valid': len(both), 'agree': agree, 'discordant': only_left + only_right,
                              'only_first': only_left, 'only_second': only_right,
                              'first_anchor_successes': sum(left[s] for s in both),
                              'conditional_loss_given_first': only_left / sum(left[s] for s in both)
                              if sum(left[s] for s in both) else None})
    payload = {'schema': 'post-n9-repeat-audit-v1', 'research_track': 'L1',
               'source_run': str(Path(run).relative_to(ROOT)), 'n9_run': str(Path(n9_run).relative_to(ROOT)),
               'subset': sorted(subset), 'pairs': pairs}
    spatial = payload['spatial_reference'] = {}
    try:
        formal = import_formal_run(n9_run, cfg['source_n9']['config'], cfg['source_n9']['final_report'].rsplit('/', 1)[0])
        formal['records'] = [row for row in formal['records']
                             if row['reset_seed'] in subset and row['condition_id'] in ('home', 'joint_x_p020')]
        table = transition_table(formal)
        for row in table:
            if row['condition_id'] == 'joint_x_p020':
                spatial[row['model_id']] = row
    except (OSError, ValueError) as error:
        payload['spatial_reference_error'] = str(error)
    payload['limits'] = ('Descriptive turnover only. For ACT, unexplained disagreement under deterministic '
                         'inference requires a reset/state/software audit; for Diffusion, large repeat '
                         'turnover weakens any single-observation home anchor. Subtracting disagreement '
                         'does not isolate a causal spatial effect.')
    payload['identity'] = digest({k: v for k, v in payload.items() if k != 'identity'})
    return payload


def repeat_csv_rows(payload):
    rows = [['model_id', 'comparison', 'jointly_valid', 'agree', 'discordant', 'only_first',
             'only_second', 'first_anchor_successes', 'conditional_loss_given_first']]
    for row in payload['pairs']:
        rows.append([row['model_id'], row['comparison'], row['jointly_valid'], row['agree'], row['discordant'],
                     row['only_first'], row['only_second'], row['first_anchor_successes'],
                     '' if row['conditional_loss_given_first'] is None else row['conditional_loss_given_first']])
    return rows


def repeat_diagnostics_markdown(payload, cfg):
    lines = ['# Noise-vs-shift diagnostic (P1 repeat-home)', '',
             f"- diagnostic run: `{payload['source_run']}`",
             f"- source N9 run: `{payload['n9_run']}`",
             f"- shared subset resets: {payload['subset'][0]}-{payload['subset'][-1]} "
             f"({len(payload['subset'])} resets, reused development cases, not a fresh confirmation set)",
             f"- budget cap: {cfg['budget']['total_active_hours_cap']} active hours", '',
             '## Repeat comparisons', '',
             '| model | comparison | jointly valid | agree | discordant | only first | only second | first anchor successes | conditional loss given first |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in payload['pairs']:
        conditional = 'n/a (no anchor successes)' if row['conditional_loss_given_first'] is None \
            else f"{row['conditional_loss_given_first']:.4f}"
        lines.append(f"| {row['model_id']} | {row['comparison']} | {row['jointly_valid']} | {row['agree']} "
                     f"| {row['discordant']} | {row['only_first']} | {row['only_second']} "
                     f"| {row['first_anchor_successes']} | {conditional} |")
    lines += ['', '## Spatial reference on the same subset resets', '']
    if payload.get('spatial_reference_error'):
        lines.append(f"spatial reference unavailable: {payload['spatial_reference_error']}")
    else:
        lines.append('| model | home->joint_x_p020 losses | loss/home successes | pairs |',
                     '|---|---:|---:|---:|')
        for model_id, row in sorted(payload['spatial_reference'].items()):
            rate = 'n/a' if row['loss_home_rate'] is None else f"{row['loss_home_rate']:.4f}"
            lines.append(f"| {model_id} | {row['loss']} | {rate} | {row['pairs']} |")
    lines += ['', payload['limits']]
    return '\n'.join(lines) + '\n'

