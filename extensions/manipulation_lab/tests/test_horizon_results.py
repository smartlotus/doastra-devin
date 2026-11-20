from pathlib import Path

import pytest

from manipulation_lab import horizon_results as results, horizon_runtime, storage, runner, cubeplace_behavior


def setup_window(tmp_path, monkeypatch, *, student_missing=False, expert_missing=False):
    plan = horizon_runtime.load_plan()
    monkeypatch.setattr(results, 'inside', lambda p: Path(p) if Path(p).is_absolute() else tmp_path / p)
    monkeypatch.setattr(storage, 'inside', lambda p: Path(p))
    monkeypatch.setattr(results, 'verify_initial_trace', lambda *a: None)
    seeds = [r['seed'] for r in plan['initial_states']]
    expert_rows = []
    for unit in plan['units']:
        run = tmp_path / unit['run']
        rows = []
        spec = plan['task_spec']
        ident = {'spec': spec, 'files': {'src/manipulation_lab/env.py': plan['environment_sha256']},
                 'initial_recipes_sha256': storage.digest(plan['initial_states'])}
        if unit['kind'] != 'expert':
            model = next(m for m in plan['models'] if f"{m['arm']}_{m['seed']}" == unit['model'])
            ident.update(execution_action_steps=unit['execution_steps'], checkpoint_training_action_steps=4,
                checkpoint_sha256=model['checkpoint_sha256'], checkpoint_path=str(tmp_path / model['checkpoint']),
                checkpoint_receipt_sha256=model['checkpoint_receipt_sha256'], train_step=10000,
                disk_floor_bytes=plan['disk_floor_bytes'], max_seconds=unit['active_cap_seconds'],
                conditions=[{'id': 'home', 'kind': 'home', 'delta': [0., 0.]}])
        for i, recipe in enumerate(plan['initial_states']):
            state = {'fixture_initial': i}
            initial = {'recipe_sha256': storage.digest(recipe), 'state': state, 'settled_state_sha256': storage.digest(state)}
            success = unit['kind'] == 'expert' or (unit.get('model', '').startswith('B_') and i < (4 if unit['execution_steps'] == 1 else 2))
            missing = (expert_missing and unit['kind'] == 'expert' and i == 19) or (student_missing and unit['id'] == 'B_886101_H1' and i == 19)
            row = {'index': i, 'seed': recipe['seed'], 'success': success, 'termination': 'technical_failure' if missing else 'success' if success else 'timeout',
                'initial_state': initial, 'steps': 10, 'clipped_actions': 1, 'trace_sha256': 'fixture',
                'inference': {'chunk_queries': 10 if unit.get('execution_steps') == 1 else 3, 'select_action_seconds': .1}}
            storage.write_json(run / 'episodes' / f'{i:03d}' / 'episode.json', row)
            rows.append(row)
        manifest = {'identity': ident, 'seeds': seeds}
        if unit['kind'] != 'expert':
            manifest['jobs'] = [{'index': i, 'seed': s, 'condition': ident['conditions'][0]} for i, s in enumerate(seeds)]
        else:
            expert_rows = rows
        storage.write_json(run / 'manifest.json', manifest)
    monkeypatch.setattr(results, 'report', lambda _: {'complete': 20, 'successes': 20, 'episodes': expert_rows})
    monkeypatch.setattr(results, 'eval_report', lambda _: {'complete': True})
    return plan


def test_paired_signal_and_technical_missing_denominators(tmp_path, monkeypatch):
    plan = setup_window(tmp_path, monkeypatch, student_missing=True, expert_missing=True)
    r = results.analyze(plan)
    assert not r['development_signal'] and not r['complete']
    assert r['expert_eligible'] == 19
    assert r['rates']['B_886101_H1']['eligible'] == 19
    assert r['rates']['B_886101_H1']['technical_missing'] == 1
    assert r['primary_control_memory']['per_seed']['886101']['paired_n'] == 19


def test_full_window_report_commit_is_idempotent_and_checks_hashes(tmp_path, monkeypatch):
    plan = setup_window(tmp_path, monkeypatch)
    r = results.analyze(plan)
    assert r['development_signal']
    assert r['primary_control_memory']['equal_seed_mean_difference_pp'] == 10
    assert r['secondary_zero_channels']['equal_seed_mean_difference_pp'] == 0
    def behavior(run):
        rows = []
        for i in range(20):
            receipt = storage.read_json(run / 'episodes' / f'{i:03d}' / 'episode.json')
            rows.append({'index': i, 'seed': receipt['seed'], 'trace_sha256': 'fixture', 'trace_path': str(run / 'episodes' / f'{i:03d}' / 'trace.npz'),
                'complete_success': receipt['success'], 'effective_lift': True, 'near_goal_after_lift': receipt['success'],
                'released_after_lift': True, 'release_distances_mm': [15. if receipt['success'] else 25.]})
        return {'eligible': 20, 'episodes': rows, 'stage_counts': dict(recorded_double_contact=20, effective_lift=20,
            near_goal_after_lift=sum(x['complete_success'] for x in rows), released_after_lift=20, complete_success=sum(x['complete_success'] for x in rows))}
    monkeypatch.setattr(cubeplace_behavior, 'aggregate_run', behavior)
    output = tmp_path / 'results'
    first = results.write_results(output, plan, r)
    assert results.write_results(output, plan, r) == first
    assert len((output / 'EPISODES.csv').read_text().splitlines()) == 161
    assert 'CP4 was not entered' in (output / 'REPORT.md').read_text()
    (output / 'REPORT.md').write_text('corrupt fixture')
    with pytest.raises(ValueError, match='artifact changed'):
        results.write_results(output, plan, r)


def test_unmatched_home_schedule_and_intervention_are_rejected(tmp_path, monkeypatch):
    plan = setup_window(tmp_path, monkeypatch)
    path = tmp_path / plan['units'][1]['run'] / 'manifest.json'
    m = storage.read_json(path)
    m['identity']['execution_action_steps'] = 3
    storage.write_json(path, m, replace=True)
    with pytest.raises(ValueError, match='identity changed'):
        results.analyze(plan)
