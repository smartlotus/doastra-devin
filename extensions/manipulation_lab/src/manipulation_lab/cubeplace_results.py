"""Read verified paired evaluation receipts without executing models."""
from .cubeplace_statistics import SEEDS, summarize, development_gate
from .evaluation import eval_report
from .storage import ROOT, digest, file_hash, inside, read_json


def verify_initial_trace(trace, initial):
    import numpy as np
    # The original trace stores six joint observations and scene poses, not the full simulator state.
    # Check those directly recorded components in addition to the full reset fingerprint.
    with np.load(trace, allow_pickle=False) as blob:
        observed = blob['observation.state'][0]
        recorded = initial['state'].get('joint_observation')
        if recorded is None:
            raise ValueError('Initial receipt lacks recorded joint observation')
        np.testing.assert_allclose(observed, recorded, rtol=0, atol=1e-7)
        np.testing.assert_allclose(blob['object_pose'][0], initial['state']['object_pose'], rtol=0, atol=1e-12)
        np.testing.assert_allclose(blob['goal_pose'][0], initial['state']['goal_pose'], rtol=0, atol=1e-12)


def paired_results(run_paths, freeze, *, stage='CP3', expert=None):
    if stage not in ('CP3', 'CP4'):
        raise ValueError('Only registered home comparison windows are supported')
    envelope = read_json(inside(freeze))
    plan = envelope['payload']
    if digest(plan) != envelope['sha256']:
        raise ValueError('Initial-state freeze checksum mismatch')
    seeds = [row['seed'] for row in plan[stage]]
    if len(seeds) != (20 if stage == 'CP3' else 40):
        raise ValueError('Registered window size mismatch')
    expected_cells = {(s, a) for s in SEEDS for a in ('A', 'B')}
    if set(run_paths) != expected_cells:
        raise ValueError('Exactly four fixed model paths are required')
    rows, identities = [], {}
    common_recipe = None
    settled_states = {}
    for (seed, arm), path in run_paths.items():
        run = inside(path)
        manifest = read_json(run / 'manifest.json')
        ident = manifest['identity']
        eval_report(run)  # Includes source archive, complete trace hash and outcome verification.
        checkpoint = inside(ident['checkpoint_path'])
        training = read_json(checkpoint.parent.parent / 'manifest.json')['identity']
        if digest(manifest['identity']) != manifest['identity_hash']:
            raise ValueError('Evaluation manifest identity changed')
        recipe = dict(training['training'])
        if recipe['seed'] != seed or recipe.get('control_memory') != ('zero_v1' if arm == 'A' else 'executed_target_v1'):
            raise ValueError('Model arm/optimizer seed mismatch')
        if ident['train_step'] != 10000 or recipe['updates'] != 10000:
            raise ValueError('Fixed final checkpoint required')
        if ident['training_identity'] != digest(training):
            raise ValueError('Evaluation/training identity mismatch')
        if file_hash(checkpoint / 'state.pt') != ident['checkpoint_sha256']:
            raise ValueError('Evaluation checkpoint bytes changed')
        if training['dataset_sha256'] != plan['bundle_file_sha256']:
            raise ValueError('Models use different training data')
        if ident['spec'] != plan['task_spec'] or manifest['seeds'] != seeds:
            raise ValueError('Physical reset schedule/task mismatch')
        if ident['files'].get('src/manipulation_lab/env.py') != plan['environment_sha256']:
            raise ValueError('Evaluation environment differs from frozen reset recipe')
        if ident.get('initial_recipes_sha256') != digest(plan[stage]):
            raise ValueError('Evaluation does not bind the frozen initial recipes')
        if [j['seed'] for j in manifest['jobs']] != seeds or any(j['condition'] != {'delta': [0., 0.], 'id': 'home', 'kind': 'home'} for j in manifest['jobs']):
            raise ValueError('Expected one home job per frozen initial state')
        recipe.pop('control_memory')
        recipe.pop('seed')
        sampler = recipe.pop('sampler_seed')
        if sampler != seed + 1:
            raise ValueError('Registered shared sampler seed mismatch')
        comparable = {'recipe': recipe, 'sampling': {k: v for k, v in training['sampling'].items() if k != 'sampler_seed'},
                      'code': training['code'], 'runtime': training['runtime']}
        if common_recipe is None:
            common_recipe = comparable
        elif comparable != common_recipe:
            raise ValueError('Non-intervention training contracts differ')
        identities[f'{arm}_{seed}'] = manifest['identity_hash']
        for job in manifest['jobs']:
            receipt_path = run / 'episodes' / f"{job['index']:03d}" / 'episode.json'
            if receipt_path.exists():
                receipt = read_json(receipt_path)
                initial = receipt.get('initial_state')
                recipe = next(r for r in plan[stage] if r['seed'] == job['seed'])
                if not initial or initial['recipe_sha256'] != digest(recipe) or digest(initial['state']) != initial['settled_state_sha256']:
                    raise ValueError('Settled initial-state receipt missing or changed')
                previous = settled_states.setdefault(job['seed'], initial['settled_state_sha256'])
                if previous != initial['settled_state_sha256']:
                    raise ValueError('Four models did not start from the same settled physical state')
                verify_initial_trace(receipt_path.parent / 'trace.npz', initial)
                status = 'technical_missing' if receipt['termination'] == 'technical_failure' else 'eligible'
                rows.append({'initial_id': job['seed'], 'optimizer_seed': seed, 'arm': arm,
                             'status': status, 'success': bool(receipt['success'])})
            else:
                rows.append({'initial_id': job['seed'], 'optimizer_seed': seed, 'arm': arm,
                             'status': 'budget_partial' if (run / f"budget_partial_{job['index']:03d}.npz").exists() else 'not_started'})
    result = summarize(rows, seeds)
    result.update(stage=stage, evaluation_identities=identities, initial_freeze_sha256=envelope['sha256'])
    if expert is not None:
        from .runner import report
        expert_run = inside(expert)
        expert_manifest = read_json(expert_run / 'manifest.json')
        if (expert_manifest['seeds'] != seeds or expert_manifest['identity']['spec'] != plan['task_spec']
                or expert_manifest['identity'].get('reset_profile', 'default') != 'default'
                or expert_manifest['identity']['files']['src/manipulation_lab/env.py'] != plan['environment_sha256']):
            raise ValueError('Expert reference window differs from frozen comparison')
        expert_result = report(expert_run)
        if expert_manifest['identity'].get('initial_recipes_sha256') != digest(plan[stage]):
            raise ValueError('Expert does not bind frozen initial recipes')
        for receipt in expert_result['episodes']:
            initial = receipt.get('initial_state')
            recipe = next(r for r in plan[stage] if r['seed'] == receipt['seed'])
            if not initial or initial['recipe_sha256'] != digest(recipe) or digest(initial['state']) != initial['settled_state_sha256']:
                raise ValueError('Expert settled initial-state receipt missing or changed')
            if settled_states.get(receipt['seed'], initial['settled_state_sha256']) != initial['settled_state_sha256']:
                raise ValueError('Expert and student settled physical initial states differ')
            verify_initial_trace(expert_run / 'episodes' / f"{receipt['index']:03d}" / 'trace.npz', initial)
        eligible = [r for r in expert_result['episodes'] if r['termination'] != 'technical_failure']
        result['expert_reference'] = {'successes': sum(r['success'] for r in eligible), 'eligible': len(eligible), 'planned': len(seeds)}
        if stage == 'CP3':
            result['budget_gate'] = development_gate(result, expert_successes=sum(r['success'] for r in eligible), expert_eligible=len(eligible))
    return result
